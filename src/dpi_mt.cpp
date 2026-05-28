// Multi-threaded DPI Engine - Fixed Version
// Architecture: Reader -> LB threads -> FP threads -> Output
// Step 2 Fix: FlowExporter hooked directly into dpi_mt.cpp

#include <iostream>
#include <fstream>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <optional>
#include <sstream>
#include <cmath>

#include "pcap_reader.h"
#include "packet_parser.h"
#include "sni_extractor.h"
#include "types.h"

using namespace PacketAnalyzer;
using namespace DPI;

// =============================================================================
// MtFlowExporter - Self-contained CSV exporter for dpi_mt.cpp
// Works with local FlowEntry (no dependency on Connection/types.h structs)
// Thread-safe: multiple FP threads can call exportFlow() concurrently.
// =============================================================================
class MtFlowExporter {
public:
    explicit MtFlowExporter(const std::string& path = "flows.csv",
                            size_t flush_every = 100,
                            int flush_interval_sec = 5)
        : path_(path)
        , flush_every_(flush_every)
        , flush_interval_sec_(flush_interval_sec)
        , last_flush_(std::chrono::steady_clock::now())
    {}

    ~MtFlowExporter() { close(); }

    bool open() {
        std::lock_guard<std::mutex> lk(mutex_);
        file_.open(path_, std::ios::out | std::ios::trunc);
        if (!file_.is_open()) {
            std::cerr << "[MtFlowExporter] ERROR: Cannot open " << path_ << "\n";
            return false;
        }
        file_ << "src_ip,dst_ip,src_port,dst_port,protocol,"
              << "app_type,sni,duration_ms,total_packets,total_bytes,"
              << "avg_packet_size,packets_per_second,bytes_per_second,is_blocked\n";
        file_.flush();
        std::cout << "[MtFlowExporter] Opened " << path_ << "\n";
        return true;
    }

    // Export a completed flow. All fields passed directly.
    void exportFlow(
        uint32_t src_ip, uint32_t dst_ip,
        uint16_t src_port, uint16_t dst_port,
        uint8_t  protocol,
        const std::string& app_type,
        const std::string& sni,
        uint64_t first_seen_ms,
        uint64_t last_seen_ms,
        uint64_t total_packets,
        uint64_t total_bytes,
        bool     is_blocked)
    {
        if (total_packets == 0) return;

        // Duration directly from PCAP timestamps — accurate even for file replay
        uint64_t duration_ms   = (last_seen_ms > first_seen_ms)
                                 ? (last_seen_ms - first_seen_ms) : 0;
        double duration_sec    = (duration_ms > 0) ? (duration_ms / 1000.0) : 0.001;
        double avg_pkt_size    = static_cast<double>(total_bytes) / total_packets;
        double pkts_per_sec    = total_packets / duration_sec;
        double bytes_per_sec   = total_bytes   / duration_sec;

        // IP to dotted-decimal
        auto ip2str = [](uint32_t ip) -> std::string {
            std::ostringstream ss;
            ss << ( ip        & 0xFF) << "."
               << ((ip >>  8) & 0xFF) << "."
               << ((ip >> 16) & 0xFF) << "."
               << ((ip >> 24) & 0xFF);
            return ss.str();
        };

        // Protocol string
        std::string proto_str;
        switch (protocol) {
            case 6:  proto_str = "TCP";  break;
            case 17: proto_str = "UDP";  break;
            case 1:  proto_str = "ICMP"; break;
            default: proto_str = std::to_string(protocol); break;
        }

        std::ostringstream row;
        row << std::fixed << std::setprecision(2);
        row << escape(ip2str(src_ip))  << ","
            << escape(ip2str(dst_ip))  << ","
            << src_port                << ","
            << dst_port                << ","
            << escape(proto_str)       << ","
            << escape(app_type)        << ","
            << escape(sni)             << ","
            << duration_ms             << ","
            << total_packets           << ","
            << total_bytes             << ","
            << avg_pkt_size            << ","
            << pkts_per_sec            << ","
            << bytes_per_sec           << ","
            << (is_blocked ? 1 : 0);

        std::lock_guard<std::mutex> lk(mutex_);
        if (!file_.is_open()) return;

        file_ << row.str() << "\n";
        rows_written_++;
        rows_since_flush_++;

        bool should_flush = (rows_since_flush_ >= flush_every_);
        if (!should_flush) {
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - last_flush_).count();
            should_flush = (elapsed >= flush_interval_sec_);
        }
        if (should_flush) {
            file_.flush();
            rows_since_flush_ = 0;
            last_flush_ = std::chrono::steady_clock::now();
        }
    }

    void close() {
        std::lock_guard<std::mutex> lk(mutex_);
        if (file_.is_open()) {
            file_.flush();
            file_.close();
            std::cout << "[MtFlowExporter] Closed. Rows written: "
                      << rows_written_ << "\n";
        }
    }

    size_t rowsWritten() const { return rows_written_; }

private:
    std::string   path_;
    std::ofstream file_;
    std::mutex    mutex_;
    size_t        flush_every_;
    int           flush_interval_sec_;
    size_t        rows_since_flush_ = 0;
    size_t        rows_written_     = 0;
    std::chrono::steady_clock::time_point last_flush_;

    static std::string escape(const std::string& s) {
        if (s.find(',') == std::string::npos &&
            s.find('"') == std::string::npos) return s;
        std::string out;
        out.reserve(s.size() + 2);
        out += '"';
        for (char c : s) { if (c == '"') out += '"'; out += c; }
        out += '"';
        return out;
    }
};

// Global singleton exporter (all FP threads share this)
static MtFlowExporter& gExporter() {
    static MtFlowExporter inst("flows.csv", 100, 5);
    return inst;
}

// =============================================================================
// Thread-Safe Queue
// =============================================================================
template<typename T>
class TSQueue {
public:
    TSQueue(size_t max_size = 10000) : max_size_(max_size), shutdown_(false) {}
    
    void push(T item) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [this] { return queue_.size() < max_size_ || shutdown_; });
        if (shutdown_) return;
        queue_.push(std::move(item));
        not_empty_.notify_one();
    }
    
    std::optional<T> pop(int timeout_ms = 100) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!not_empty_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                  [this] { return !queue_.empty() || shutdown_; })) {
            return std::nullopt;
        }
        if (queue_.empty()) return std::nullopt;
        T item = std::move(queue_.front());
        queue_.pop();
        not_full_.notify_one();
        return item;
    }
    
    void shutdown() {
        std::lock_guard<std::mutex> lock(mutex_);
        shutdown_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }
    
    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }
    
    bool is_shutdown() const { return shutdown_; }

private:
    std::queue<T> queue_;
    mutable std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    size_t max_size_;
    std::atomic<bool> shutdown_;
};

// =============================================================================
// Packet Job
// =============================================================================
struct Packet {
    uint32_t id;
    uint32_t ts_sec;
    uint32_t ts_usec;
    FiveTuple tuple;
    std::vector<uint8_t> data;
    uint8_t tcp_flags;
    size_t payload_offset;
    size_t payload_length;
};

// =============================================================================
// Flow Entry — now includes timestamps for CSV export
// =============================================================================
struct FlowEntry {
    FiveTuple  tuple;
    AppType    app_type  = AppType::UNKNOWN;
    std::string sni;
    uint64_t   packets   = 0;
    uint64_t   bytes     = 0;
    bool       blocked   = false;
    bool       classified = false;

    // NEW: timestamps needed for duration_ms calculation
    uint64_t first_seen_ms = 0;  // ms from PCAP ts_sec/ts_usec
    uint64_t last_seen_ms  = 0;  // ms from PCAP ts_sec/ts_usec
};

// =============================================================================
// Blocking Rules
// =============================================================================
class Rules {
public:
    void blockIP(const std::string& ip) {
        std::lock_guard<std::mutex> lock(mutex_);
        blocked_ips_.insert(parseIP(ip));
        std::cout << "[Rules] Blocked IP: " << ip << "\n";
    }
    
    void blockApp(const std::string& app) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int i = 0; i < static_cast<int>(AppType::APP_COUNT); i++) {
            if (appTypeToString(static_cast<AppType>(i)) == app) {
                blocked_apps_.insert(static_cast<AppType>(i));
                std::cout << "[Rules] Blocked app: " << app << "\n";
                return;
            }
        }
        std::cerr << "[Rules] Unknown app: " << app << "\n";
    }
    
    void blockDomain(const std::string& domain) {
        std::lock_guard<std::mutex> lock(mutex_);
        blocked_domains_.push_back(domain);
        std::cout << "[Rules] Blocked domain: " << domain << "\n";
    }
    
    bool isBlocked(uint32_t src_ip, AppType app, const std::string& sni) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (blocked_ips_.count(src_ip)) return true;
        if (blocked_apps_.count(app)) return true;
        for (const auto& dom : blocked_domains_) {
            if (sni.find(dom) != std::string::npos) return true;
        }
        return false;
    }

private:
    static uint32_t parseIP(const std::string& ip) {
        uint32_t result = 0;
        int octet = 0, shift = 0;
        for (char c : ip) {
            if (c == '.') { result |= (octet << shift); shift += 8; octet = 0; }
            else if (c >= '0' && c <= '9') octet = octet * 10 + (c - '0');
        }
        return result | (octet << shift);
    }
    
    mutable std::mutex mutex_;
    std::unordered_set<uint32_t> blocked_ips_;
    std::unordered_set<AppType> blocked_apps_;
    std::vector<std::string> blocked_domains_;
};

// =============================================================================
// Statistics (thread-safe)
// =============================================================================
struct Stats {
    std::atomic<uint64_t> total_packets{0};
    std::atomic<uint64_t> total_bytes{0};
    std::atomic<uint64_t> forwarded{0};
    std::atomic<uint64_t> dropped{0};
    std::atomic<uint64_t> tcp_packets{0};
    std::atomic<uint64_t> udp_packets{0};
    
    std::mutex app_mutex;
    std::unordered_map<AppType, uint64_t> app_counts;
    std::unordered_map<std::string, AppType> detected_snis;
    
    void recordApp(AppType app, const std::string& sni) {
        std::lock_guard<std::mutex> lock(app_mutex);
        app_counts[app]++;
        if (!sni.empty()) {
            detected_snis[sni] = app;
        }
    }
};

// =============================================================================
// Helper: export one FlowEntry to CSV via gExporter()
// =============================================================================
static void exportFlowEntry(const FlowEntry& flow) {
    gExporter().exportFlow(
        flow.tuple.src_ip,
        flow.tuple.dst_ip,
        flow.tuple.src_port,
        flow.tuple.dst_port,
        flow.tuple.protocol,
        appTypeToString(flow.app_type),
        flow.sni,
        flow.first_seen_ms,
        flow.last_seen_ms,
        flow.packets,
        flow.bytes,
        flow.blocked
    );
}

// TCP flag masks
static constexpr uint8_t TCP_FIN = 0x01;
static constexpr uint8_t TCP_RST = 0x04;

// =============================================================================
// Fast Path Processor (one per FP thread)
// =============================================================================
class FastPath {
public:
    FastPath(int id, Rules* rules, Stats* stats, TSQueue<Packet>* output_queue)
        : id_(id), rules_(rules), stats_(stats), output_queue_(output_queue) {}
    
    void start() {
        running_ = true;
        thread_ = std::thread(&FastPath::run, this);
    }
    
    // Stop: drain remaining flows to CSV before exiting
    void stop() {
        running_ = false;
        input_queue_.shutdown();
        if (thread_.joinable()) thread_.join();
        // Export all flows still in table (timeout/end-of-capture)
        flushAllFlows();
    }
    
    TSQueue<Packet>& queue() { return input_queue_; }
    uint64_t processed() const { return processed_; }

private:
    int id_;
    Rules* rules_;
    Stats* stats_;
    TSQueue<Packet>* output_queue_;
    TSQueue<Packet> input_queue_;
    std::unordered_map<FiveTuple, FlowEntry, FiveTupleHash> flows_;
    
    std::atomic<bool> running_{false};
    std::thread thread_;
    std::atomic<uint64_t> processed_{0};
    
    void run() {
        auto last_cleanup = std::chrono::steady_clock::now();

        while (running_) {
            auto pkt_opt = input_queue_.pop(100);
            if (!pkt_opt) {
                // Periodic stale-flow cleanup (every 30 seconds)
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::seconds>(
                        now - last_cleanup).count() >= 30) {
                    cleanupStaleFlows(now);
                    last_cleanup = now;
                }
                continue;
            }
            
            processed_++;
            Packet& pkt = *pkt_opt;
            // Use PCAP packet timestamps for accurate duration calculation
            // (steady_clock::now() gives ~0ms duration when reading from file)
            uint64_t pkt_ms = (uint64_t)pkt.ts_sec * 1000ULL
                            + (uint64_t)pkt.ts_usec / 1000ULL;

            // Get or create flow
            auto it = flows_.find(pkt.tuple);
            if (it == flows_.end()) {
                FlowEntry fe;
                fe.tuple         = pkt.tuple;
                fe.first_seen_ms = pkt_ms;
                fe.last_seen_ms  = pkt_ms;
                auto ins = flows_.emplace(pkt.tuple, std::move(fe));
                it = ins.first;
            }

            FlowEntry& flow = it->second;
            flow.last_seen_ms = pkt_ms;
            flow.packets++;
            flow.bytes += pkt.data.size();
            
            // Classify if not done yet
            if (!flow.classified) {
                classifyFlow(pkt, flow);
            }
            
            // Check blocking
            if (!flow.blocked) {
                flow.blocked = rules_->isBlocked(
                    pkt.tuple.src_ip, flow.app_type, flow.sni);
            }
            
            // Record stats
            stats_->recordApp(flow.app_type, flow.sni);
            
            // Forward or drop
            if (flow.blocked) {
                stats_->dropped++;
            } else {
                stats_->forwarded++;
                output_queue_->push(std::move(pkt));
            }

            // -------------------------------------------------------
            // FLOW CLOSE: export to CSV on FIN or RST
            // -------------------------------------------------------
            bool is_fin = (pkt.tcp_flags & TCP_FIN) != 0;
            bool is_rst = (pkt.tcp_flags & TCP_RST) != 0;
            if (is_fin || is_rst) {
                exportFlowEntry(flow);
                flows_.erase(it);   // remove closed flow from table
            }
        }
    }

    // Export and remove flows idle for > 60 seconds
    void cleanupStaleFlows(std::chrono::steady_clock::time_point now) {
        uint64_t now_ms = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()).count();
        for (auto it = flows_.begin(); it != flows_.end(); ) {
            uint64_t idle_ms = now_ms - it->second.last_seen_ms;
            if (idle_ms >= 60000) {  // 60 seconds in ms
                exportFlowEntry(it->second);
                it = flows_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Called from stop() — export everything still open
    void flushAllFlows() {
        for (auto& [tuple, flow] : flows_) {
            exportFlowEntry(flow);
        }
        flows_.clear();
    }
    
    void classifyFlow(Packet& pkt, FlowEntry& flow) {
        if (pkt.tuple.dst_port == 443 && pkt.payload_length > 5) {
            const uint8_t* payload = pkt.data.data() + pkt.payload_offset;
            auto sni = SNIExtractor::extract(payload, pkt.payload_length);
            if (sni) {
                flow.sni       = *sni;
                flow.app_type  = sniToAppType(*sni);
                flow.classified = true;
                return;
            }
        }
        if (pkt.tuple.dst_port == 80 && pkt.payload_length > 10) {
            const uint8_t* payload = pkt.data.data() + pkt.payload_offset;
            auto host = HTTPHostExtractor::extract(payload, pkt.payload_length);
            if (host) {
                flow.sni       = *host;
                flow.app_type  = sniToAppType(*host);
                flow.classified = true;
                return;
            }
        }
        if (pkt.tuple.dst_port == 53 || pkt.tuple.src_port == 53) {
            flow.app_type  = AppType::DNS;
            flow.classified = true;
            return;
        }
        if (pkt.tuple.dst_port == 443) {
            flow.app_type = AppType::HTTPS;
        } else if (pkt.tuple.dst_port == 80) {
            flow.app_type = AppType::HTTP;
        }
    }
};

// =============================================================================
// Load Balancer (one per LB thread)
// =============================================================================
class LoadBalancer {
public:
    LoadBalancer(int id, std::vector<FastPath*> fps)
        : id_(id), fps_(std::move(fps)), num_fps_(fps_.size()) {}
    
    void start() {
        running_ = true;
        thread_ = std::thread(&LoadBalancer::run, this);
    }
    
    void stop() {
        running_ = false;
        input_queue_.shutdown();
        if (thread_.joinable()) thread_.join();
    }
    
    TSQueue<Packet>& queue() { return input_queue_; }
    uint64_t dispatched() const { return dispatched_; }

private:
    int id_;
    std::vector<FastPath*> fps_;
    size_t num_fps_;
    TSQueue<Packet> input_queue_;
    
    std::atomic<bool> running_{false};
    std::thread thread_;
    std::atomic<uint64_t> dispatched_{0};
    
    void run() {
        while (running_) {
            auto pkt_opt = input_queue_.pop(100);
            if (!pkt_opt) continue;
            FiveTupleHash hasher;
            size_t fp_idx = hasher(pkt_opt->tuple) % num_fps_;
            fps_[fp_idx]->queue().push(std::move(*pkt_opt));
            dispatched_++;
        }
    }
};

// =============================================================================
// DPI Engine
// =============================================================================
class DPIEngine {
public:
    struct Config {
        int num_lbs    = 2;
        int fps_per_lb = 2;
    };
    
    DPIEngine(const Config& cfg) : config_(cfg) {
        int total_fps = cfg.num_lbs * cfg.fps_per_lb;
        
        std::cout << "\n";
        std::cout << "╔══════════════════════════════════════════════════════════════╗\n";
        std::cout << "║              DPI ENGINE v2.0 (Multi-threaded)                 ║\n";
        std::cout << "╠══════════════════════════════════════════════════════════════╣\n";
        std::cout << "║ Load Balancers: " << std::setw(2) << cfg.num_lbs 
                  << "    FPs per LB: " << std::setw(2) << cfg.fps_per_lb
                  << "    Total FPs: " << std::setw(2) << total_fps << "     ║\n";
        std::cout << "╚══════════════════════════════════════════════════════════════╝\n\n";
        
        for (int i = 0; i < total_fps; i++) {
            fps_.push_back(std::make_unique<FastPath>(i, &rules_, &stats_, &output_queue_));
        }
        
        for (int lb = 0; lb < cfg.num_lbs; lb++) {
            std::vector<FastPath*> lb_fps;
            int start = lb * cfg.fps_per_lb;
            for (int i = 0; i < cfg.fps_per_lb; i++) {
                lb_fps.push_back(fps_[start + i].get());
            }
            lbs_.push_back(std::make_unique<LoadBalancer>(lb, std::move(lb_fps)));
        }
    }
    
    void blockIP(const std::string& ip)     { rules_.blockIP(ip); }
    void blockApp(const std::string& app)   { rules_.blockApp(app); }
    void blockDomain(const std::string& dom){ rules_.blockDomain(dom); }
    
    bool process(const std::string& input_file, const std::string& output_file) {
        // Open CSV exporter FIRST
        if (!gExporter().open()) {
            std::cerr << "[DPIEngine] WARNING: Could not open flows.csv\n";
        }

        PcapReader reader;
        if (!reader.open(input_file)) return false;
        
        std::ofstream output(output_file, std::ios::binary);
        if (!output.is_open()) {
            std::cerr << "Cannot open output file\n";
            return false;
        }
        
        const auto& hdr = reader.getGlobalHeader();
        output.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        
        // Start all threads
        for (auto& fp : fps_) fp->start();
        for (auto& lb : lbs_) lb->start();
        
        std::atomic<bool> output_running{true};
        std::thread output_thread([&]() {
            while (output_running || output_queue_.size() > 0) {
                auto pkt_opt = output_queue_.pop(50);
                if (!pkt_opt) continue;
                
                PcapPacketHeader phdr;
                phdr.ts_sec  = pkt_opt->ts_sec;
                phdr.ts_usec = pkt_opt->ts_usec;
                phdr.incl_len = pkt_opt->data.size();
                phdr.orig_len = pkt_opt->data.size();
                
                output.write(reinterpret_cast<const char*>(&phdr), sizeof(phdr));
                output.write(reinterpret_cast<const char*>(pkt_opt->data.data()),
                             pkt_opt->data.size());
            }
        });
        
        std::cout << "[Reader] Processing packets...\n";
        RawPacket raw;
        ParsedPacket parsed;
        uint32_t pkt_id = 0;
        
        while (reader.readNextPacket(raw)) {
            if (!PacketParser::parse(raw, parsed)) continue;
            if (!parsed.has_ip || (!parsed.has_tcp && !parsed.has_udp)) continue;
            
            Packet pkt;
            pkt.id      = pkt_id++;
            pkt.ts_sec  = raw.header.ts_sec;
            pkt.ts_usec = raw.header.ts_usec;
            pkt.tcp_flags = parsed.tcp_flags;
            pkt.data    = std::move(raw.data);
            
            auto parseIP = [](const std::string& ip) -> uint32_t {
                uint32_t result = 0;
                int octet = 0, shift = 0;
                for (char c : ip) {
                    if (c == '.') { result |= (octet << shift); shift += 8; octet = 0; }
                    else if (c >= '0' && c <= '9') octet = octet * 10 + (c - '0');
                }
                return result | (octet << shift);
            };
            
            pkt.tuple.src_ip   = parseIP(parsed.src_ip);
            pkt.tuple.dst_ip   = parseIP(parsed.dest_ip);
            pkt.tuple.src_port = parsed.src_port;
            pkt.tuple.dst_port = parsed.dest_port;
            pkt.tuple.protocol = parsed.protocol;
            
            pkt.payload_offset = 14;
            if (pkt.data.size() > 14) {
                uint8_t ip_ihl = pkt.data[14] & 0x0F;
                pkt.payload_offset += ip_ihl * 4;
                if (parsed.has_tcp && pkt.payload_offset + 12 < pkt.data.size()) {
                    uint8_t tcp_off = (pkt.data[pkt.payload_offset + 12] >> 4) & 0x0F;
                    pkt.payload_offset += tcp_off * 4;
                } else if (parsed.has_udp) {
                    pkt.payload_offset += 8;
                }
                pkt.payload_length = (pkt.payload_offset < pkt.data.size())
                    ? pkt.data.size() - pkt.payload_offset : 0;
            }
            
            stats_.total_packets++;
            stats_.total_bytes += pkt.data.size();
            if (parsed.has_tcp) stats_.tcp_packets++;
            else if (parsed.has_udp) stats_.udp_packets++;
            
            FiveTupleHash hasher;
            size_t lb_idx = hasher(pkt.tuple) % lbs_.size();
            lbs_[lb_idx]->queue().push(std::move(pkt));
        }
        
        std::cout << "[Reader] Done reading " << pkt_id << " packets\n";
        reader.close();
        
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        
        // Stop order: LBs first, then FPs (FPs flush remaining flows on stop)
        for (auto& lb : lbs_) lb->stop();
        for (auto& fp : fps_) fp->stop();   // <-- flushAllFlows() called here
        
        output_running = false;
        output_queue_.shutdown();
        output_thread.join();
        output.close();

        // Final CSV flush
        gExporter().close();
        std::cout << "[FlowExporter] Total flows exported: "
                  << gExporter().rowsWritten() << "\n";

        printReport();
        return true;
    }

private:
    Config config_;
    Rules  rules_;
    Stats  stats_;
    TSQueue<Packet> output_queue_;
    std::vector<std::unique_ptr<FastPath>> fps_;
    std::vector<std::unique_ptr<LoadBalancer>> lbs_;
    
    void printReport() {
        std::cout << "\n";
        std::cout << "╔══════════════════════════════════════════════════════════════╗\n";
        std::cout << "║                      PROCESSING REPORT                        ║\n";
        std::cout << "╠══════════════════════════════════════════════════════════════╣\n";
        std::cout << "║ Total Packets:      " << std::setw(12) << stats_.total_packets.load() << "                           ║\n";
        std::cout << "║ Total Bytes:        " << std::setw(12) << stats_.total_bytes.load()   << "                           ║\n";
        std::cout << "║ TCP Packets:        " << std::setw(12) << stats_.tcp_packets.load()   << "                           ║\n";
        std::cout << "║ UDP Packets:        " << std::setw(12) << stats_.udp_packets.load()   << "                           ║\n";
        std::cout << "╠══════════════════════════════════════════════════════════════╣\n";
        std::cout << "║ Forwarded:          " << std::setw(12) << stats_.forwarded.load()     << "                           ║\n";
        std::cout << "║ Dropped:            " << std::setw(12) << stats_.dropped.load()       << "                           ║\n";
        std::cout << "╠══════════════════════════════════════════════════════════════╣\n";
        std::cout << "║ THREAD STATISTICS                                             ║\n";
        for (size_t i = 0; i < lbs_.size(); i++)
            std::cout << "║   LB" << i << " dispatched:   " << std::setw(12) << lbs_[i]->dispatched() << "                           ║\n";
        for (size_t i = 0; i < fps_.size(); i++)
            std::cout << "║   FP" << i << " processed:    " << std::setw(12) << fps_[i]->processed()  << "                           ║\n";
        
        std::cout << "╠══════════════════════════════════════════════════════════════╣\n";
        std::cout << "║                   APPLICATION BREAKDOWN                       ║\n";
        std::cout << "╠══════════════════════════════════════════════════════════════╣\n";
        
        std::lock_guard<std::mutex> lock(stats_.app_mutex);
        std::vector<std::pair<AppType, uint64_t>> sorted_apps(
            stats_.app_counts.begin(), stats_.app_counts.end());
        std::sort(sorted_apps.begin(), sorted_apps.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        
        uint64_t total = stats_.total_packets.load();
        for (const auto& [app, count] : sorted_apps) {
            double pct = total > 0 ? (100.0 * count / total) : 0;
            int bar = static_cast<int>(pct / 5);
            std::string bar_str(bar, '#');
            std::cout << "║ " << std::setw(15) << std::left  << appTypeToString(app)
                      << std::setw(8)  << std::right << count
                      << " " << std::setw(5) << std::fixed << std::setprecision(1) << pct << "% "
                      << std::setw(20) << std::left  << bar_str << "  ║\n";
        }
        std::cout << "╚══════════════════════════════════════════════════════════════╝\n";
        
        if (!stats_.detected_snis.empty()) {
            std::cout << "\n[Detected Domains/SNIs]\n";
            for (const auto& [sni, app] : stats_.detected_snis)
                std::cout << "  - " << sni << " -> " << appTypeToString(app) << "\n";
        }
    }
};

// =============================================================================
// Main
// =============================================================================
void printUsage(const char* prog) {
    std::cout << R"(
DPI Engine v2.0 - Multi-threaded Deep Packet Inspection
========================================================

Usage: )" << prog << R"( <input.pcap> <output.pcap> [options]

Options:
  --block-ip <ip>        Block source IP
  --block-app <app>      Block application (YouTube, Facebook, etc.)
  --block-domain <dom>   Block domain (substring match)
  --lbs <n>              Number of load balancer threads (default: 2)
  --fps <n>              FP threads per LB (default: 2)

Example:
  )" << prog << R"( capture.pcap filtered.pcap --block-app YouTube --block-ip 192.168.1.50
)";
}

int main(int argc, char* argv[]) {
    if (argc < 3) { printUsage(argv[0]); return 1; }
    
    std::string input  = argv[1];
    std::string output = argv[2];
    
    DPIEngine::Config cfg;
    std::vector<std::string> block_ips, block_apps, block_domains;
    
    for (int i = 3; i < argc; i++) {
        std::string arg = argv[i];
        if      (arg == "--block-ip"     && i+1 < argc) block_ips.push_back(argv[++i]);
        else if (arg == "--block-app"    && i+1 < argc) block_apps.push_back(argv[++i]);
        else if (arg == "--block-domain" && i+1 < argc) block_domains.push_back(argv[++i]);
        else if (arg == "--lbs"          && i+1 < argc) cfg.num_lbs    = std::stoi(argv[++i]);
        else if (arg == "--fps"          && i+1 < argc) cfg.fps_per_lb = std::stoi(argv[++i]);
    }
    
    DPIEngine engine(cfg);
    for (const auto& ip  : block_ips)      engine.blockIP(ip);
    for (const auto& app : block_apps)     engine.blockApp(app);
    for (const auto& dom : block_domains)  engine.blockDomain(dom);
    
    if (!engine.process(input, output)) return 1;
    
    std::cout << "\nOutput PCAP written to: " << output << "\n";
    std::cout << "Flow CSV written to:    flows.csv\n";
    return 0;
}