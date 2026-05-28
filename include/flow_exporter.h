#ifndef FLOW_EXPORTER_H
#define FLOW_EXPORTER_H

// ============================================================================
// FlowExporter - Writes completed network flows to flows.csv
// ============================================================================
// Called by ConnectionTracker whenever a flow closes (FIN, RST, or timeout).
// Thread-safe: multiple FP threads can call exportFlow() concurrently.
//
// CSV columns:
//   src_ip, dst_ip, src_port, dst_port, protocol, app_type, sni,
//   duration_ms, total_packets, total_bytes, avg_packet_size,
//   packets_per_second, bytes_per_second, is_blocked
// ============================================================================

#include "types.h"
#include <string>
#include <fstream>
#include <mutex>
#include <atomic>
#include <chrono>

namespace DPI {

class FlowExporter {
public:
    // output_path: path to CSV file (created/overwritten on open)
    // flush_every: flush to disk after this many rows (default 100)
    // flush_interval_sec: also flush if this many seconds pass (default 5)
    explicit FlowExporter(const std::string& output_path = "flows.csv",
                          size_t flush_every = 100,
                          int    flush_interval_sec = 5);

    ~FlowExporter();

    // Open the CSV file and write the header row.
    // Call once before any exportFlow() calls.
    bool open();

    // Export one completed flow. Thread-safe.
    void exportFlow(const Connection& conn);

    // Force flush and close the file.
    void close();

    // How many rows have been written so far.
    size_t rowsWritten() const { return rows_written_.load(); }

private:
    std::string   output_path_;
    std::ofstream file_;
    std::mutex    mutex_;

    size_t flush_every_;
    int    flush_interval_sec_;
    size_t rows_since_flush_ = 0;

    std::atomic<size_t> rows_written_{0};
    std::chrono::steady_clock::time_point last_flush_;

    // Build one CSV row from a Connection object
    std::string buildRow(const Connection& conn) const;

    // Helper: escape a string field (wraps in quotes if it contains commas)
    static std::string escapeField(const std::string& s);
};

// ============================================================================
// Singleton accessor - one global exporter shared across all FP threads.
// Usage:
//   FlowExporter::instance().open();
//   FlowExporter::instance().exportFlow(conn);
// ============================================================================
class GlobalFlowExporter {
public:
    static FlowExporter& instance() {
        static FlowExporter inst("flows.csv", 100, 5);
        return inst;
    }

    // Prevent copying
    GlobalFlowExporter() = delete;
};

} // namespace DPI

#endif // FLOW_EXPORTER_H