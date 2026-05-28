#include "flow_exporter.h"
#include <sstream>
#include <iomanip>
#include <iostream>
#include <cmath>

namespace DPI {

// ============================================================================
// Constructor / Destructor
// ============================================================================

FlowExporter::FlowExporter(const std::string& output_path,
                           size_t flush_every,
                           int    flush_interval_sec)
    : output_path_(output_path)
    , flush_every_(flush_every)
    , flush_interval_sec_(flush_interval_sec)
    , last_flush_(std::chrono::steady_clock::now())
{}

FlowExporter::~FlowExporter() {
    close();
}

// ============================================================================
// open() - Create the CSV file and write the header row
// ============================================================================

bool FlowExporter::open() {
    std::lock_guard<std::mutex> lock(mutex_);

    file_.open(output_path_, std::ios::out | std::ios::trunc);
    if (!file_.is_open()) {
        std::cerr << "[FlowExporter] ERROR: Cannot open " << output_path_ << "\n";
        return false;
    }

    // Write CSV header
    file_ << "src_ip,dst_ip,src_port,dst_port,protocol,"
          << "app_type,sni,duration_ms,total_packets,total_bytes,"
          << "avg_packet_size,packets_per_second,bytes_per_second,is_blocked\n";

    file_.flush();
    last_flush_ = std::chrono::steady_clock::now();

    std::cout << "[FlowExporter] Opened " << output_path_ << "\n";
    return true;
}

// ============================================================================
// exportFlow() - Write one completed flow as a CSV row. Thread-safe.
// ============================================================================

void FlowExporter::exportFlow(const Connection& conn) {
    // Skip flows with zero packets (never actually saw traffic)
    uint64_t total_packets = conn.packets_in + conn.packets_out;
    if (total_packets == 0) return;

    std::string row = buildRow(conn);

    std::lock_guard<std::mutex> lock(mutex_);

    if (!file_.is_open()) return;

    file_ << row << "\n";
    rows_written_++;
    rows_since_flush_++;

    // Flush every N rows
    bool should_flush = (rows_since_flush_ >= flush_every_);

    // Also flush if flush_interval_sec has passed
    if (!should_flush) {
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
            now - last_flush_).count();
        should_flush = (elapsed >= flush_interval_sec_);
    }

    if (should_flush) {
        file_.flush();
        rows_since_flush_ = 0;
        last_flush_ = std::chrono::steady_clock::now();
    }
}

// ============================================================================
// close() - Flush and close the file
// ============================================================================

void FlowExporter::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) {
        file_.flush();
        file_.close();
        std::cout << "[FlowExporter] Closed. Total rows written: "
                  << rows_written_.load() << "\n";
    }
}

// ============================================================================
// buildRow() - Build a single CSV row from a Connection
// ============================================================================

std::string FlowExporter::buildRow(const Connection& conn) const {
    // ---- Compute derived stats ----

    uint64_t total_packets = conn.packets_in  + conn.packets_out;
    uint64_t total_bytes   = conn.bytes_in    + conn.bytes_out;

    // Duration in milliseconds
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        conn.last_seen - conn.first_seen).count();

    // Avoid division by zero
    double duration_sec     = (duration_ms > 0) ? (duration_ms / 1000.0) : 0.001;
    double avg_packet_size  = (total_packets > 0)
                              ? (static_cast<double>(total_bytes) / total_packets)
                              : 0.0;
    double packets_per_sec  = total_packets / duration_sec;
    double bytes_per_sec    = total_bytes   / duration_sec;

    // Protocol string
    std::string protocol_str;
    switch (conn.tuple.protocol) {
        case 6:  protocol_str = "TCP";   break;
        case 17: protocol_str = "UDP";   break;
        case 1:  protocol_str = "ICMP";  break;
        default: protocol_str = std::to_string(conn.tuple.protocol); break;
    }

    // IP addresses (convert from uint32 back to dotted-decimal)
    auto ipToStr = [](uint32_t ip) -> std::string {
        std::ostringstream ss;
        // Stored in network order (big-endian) after being memcpy'd
        ss << ( ip        & 0xFF) << "."
           << ((ip >>  8) & 0xFF) << "."
           << ((ip >> 16) & 0xFF) << "."
           << ((ip >> 24) & 0xFF);
        return ss.str();
    };

    bool is_blocked = (conn.state  == ConnectionState::BLOCKED ||
                       conn.action == PacketAction::DROP);

    // ---- Assemble row ----

    std::ostringstream row;
    row << std::fixed << std::setprecision(2);

    row << escapeField(ipToStr(conn.tuple.src_ip))    << ","  // src_ip
        << escapeField(ipToStr(conn.tuple.dst_ip))    << ","  // dst_ip
        << conn.tuple.src_port                        << ","  // src_port
        << conn.tuple.dst_port                        << ","  // dst_port
        << escapeField(protocol_str)                  << ","  // protocol
        << escapeField(appTypeToString(conn.app_type))<< ","  // app_type
        << escapeField(conn.sni)                      << ","  // sni
        << duration_ms                                << ","  // duration_ms
        << total_packets                              << ","  // total_packets
        << total_bytes                                << ","  // total_bytes
        << avg_packet_size                            << ","  // avg_packet_size
        << packets_per_sec                            << ","  // packets_per_second
        << bytes_per_sec                              << ","  // bytes_per_second
        << (is_blocked ? 1 : 0);                             // is_blocked

    return row.str();
}

// ============================================================================
// escapeField() - Wrap field in quotes if it contains a comma
// ============================================================================

std::string FlowExporter::escapeField(const std::string& s) {
    if (s.find(',') != std::string::npos ||
        s.find('"') != std::string::npos) {
        // Escape internal quotes by doubling them
        std::string escaped;
        escaped.reserve(s.size() + 2);
        escaped += '"';
        for (char c : s) {
            if (c == '"') escaped += '"';
            escaped += c;
        }
        escaped += '"';
        return escaped;
    }
    return s;
}

} // namespace DPI