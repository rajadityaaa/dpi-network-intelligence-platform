#include <gtest/gtest.h>
#include "packet_parser.h"
#include "pcap_reader.h"

using namespace PacketAnalyzer;

// ============================================================
// Helper: build a minimal raw Ethernet+IPv4+TCP packet
// ============================================================
static RawPacket makeTCPPacket(
    uint32_t src_ip, uint32_t dst_ip,
    uint16_t src_port, uint16_t dst_port,
    uint8_t  tcp_flags = 0x02)           // SYN by default
{
    // We build the bytes manually so the test owns every bit
    std::vector<uint8_t> buf;

    // --- Ethernet header (14 bytes) ---
    // dst MAC
    buf.insert(buf.end(), {0xff, 0xff, 0xff, 0xff, 0xff, 0xff});
    // src MAC
    buf.insert(buf.end(), {0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff});
    // EtherType = IPv4 (0x0800, big-endian)
    buf.push_back(0x08); buf.push_back(0x00);

    // --- IPv4 header (20 bytes) ---
    buf.push_back(0x45);                       // version=4, IHL=5
    buf.push_back(0x00);                       // DSCP/ECN
    uint16_t total_len = 20 + 20;              // IP hdr + TCP hdr, no payload
    buf.push_back((total_len >> 8) & 0xFF);
    buf.push_back(total_len & 0xFF);
    buf.insert(buf.end(), {0x00, 0x01});       // ID
    buf.insert(buf.end(), {0x00, 0x00});       // flags/frag
    buf.push_back(64);                         // TTL
    buf.push_back(6);                          // Protocol = TCP
    buf.insert(buf.end(), {0x00, 0x00});       // checksum (we don't validate it)
    // src IP (network byte order = big-endian)
    buf.push_back((src_ip >> 24) & 0xFF);
    buf.push_back((src_ip >> 16) & 0xFF);
    buf.push_back((src_ip >>  8) & 0xFF);
    buf.push_back((src_ip      ) & 0xFF);
    // dst IP
    buf.push_back((dst_ip >> 24) & 0xFF);
    buf.push_back((dst_ip >> 16) & 0xFF);
    buf.push_back((dst_ip >>  8) & 0xFF);
    buf.push_back((dst_ip      ) & 0xFF);

    // --- TCP header (20 bytes) ---
    buf.push_back((src_port >> 8) & 0xFF);
    buf.push_back(src_port & 0xFF);
    buf.push_back((dst_port >> 8) & 0xFF);
    buf.push_back(dst_port & 0xFF);
    buf.insert(buf.end(), {0x00, 0x00, 0x00, 0x01}); // seq
    buf.insert(buf.end(), {0x00, 0x00, 0x00, 0x00}); // ack
    buf.push_back(0x50);                              // data offset = 5 (20 bytes)
    buf.push_back(tcp_flags);
    buf.insert(buf.end(), {0xFF, 0xFF});              // window
    buf.insert(buf.end(), {0x00, 0x00});              // checksum
    buf.insert(buf.end(), {0x00, 0x00});              // urgent

    RawPacket pkt;
    pkt.header.ts_sec  = 1700000000;
    pkt.header.ts_usec = 123456;
    pkt.header.incl_len = static_cast<uint32_t>(buf.size());
    pkt.header.orig_len = static_cast<uint32_t>(buf.size());
    pkt.data = std::move(buf);
    return pkt;
}

// ============================================================
// Test 1: Parse a valid TCP/IPv4 packet
// ============================================================
TEST(PacketParserTest, ParseValidTCPPacket) {
    // 192.168.1.100 -> 8.8.8.8  port 54321 -> 443
    RawPacket raw = makeTCPPacket(
        0xC0A80164,  // 192.168.1.100
        0x08080808,  // 8.8.8.8
        54321, 443,
        0x02         // SYN
    );

    ParsedPacket parsed;
    ASSERT_TRUE(PacketParser::parse(raw, parsed));

    // Ethernet
    EXPECT_EQ(parsed.ether_type, 0x0800u);    // IPv4
    EXPECT_EQ(parsed.src_mac,  "aa:bb:cc:dd:ee:ff");
    EXPECT_EQ(parsed.dest_mac, "ff:ff:ff:ff:ff:ff");

    // IP
    EXPECT_TRUE(parsed.has_ip);
    EXPECT_EQ(parsed.ip_version, 4u);
    EXPECT_EQ(parsed.src_ip,  "192.168.1.100");
    EXPECT_EQ(parsed.dest_ip, "8.8.8.8");
    EXPECT_EQ(parsed.ttl, 64u);
    EXPECT_EQ(parsed.protocol, 6u);  // TCP

    // TCP
    EXPECT_TRUE(parsed.has_tcp);
    EXPECT_FALSE(parsed.has_udp);
    EXPECT_EQ(parsed.src_port,  54321u);
    EXPECT_EQ(parsed.dest_port, 443u);
    EXPECT_EQ(parsed.tcp_flags, 0x02u);  // SYN

    // Timestamps
    EXPECT_EQ(parsed.timestamp_sec,  1700000000u);
    EXPECT_EQ(parsed.timestamp_usec, 123456u);
}

// ============================================================
// Test 2: Packet too short to contain Ethernet header
// ============================================================
TEST(PacketParserTest, RejectTooShortPacket) {
    RawPacket raw;
    raw.header = {0, 0, 5, 5};
    raw.data   = {0x00, 0x01, 0x02, 0x03, 0x04};  // only 5 bytes

    ParsedPacket parsed;
    EXPECT_FALSE(PacketParser::parse(raw, parsed));
}

// ============================================================
// Test 3: TCP flags helper string
// ============================================================
TEST(PacketParserTest, TCPFlagsToString) {
    EXPECT_EQ(PacketParser::tcpFlagsToString(0x02), "SYN");
    EXPECT_EQ(PacketParser::tcpFlagsToString(0x12), "SYN ACK");
    EXPECT_EQ(PacketParser::tcpFlagsToString(0x01), "FIN");
    EXPECT_EQ(PacketParser::tcpFlagsToString(0x00), "none");
}

// ============================================================
// Test 4: IP to string helper
// ============================================================
TEST(PacketParserTest, IpToString) {
    // ipToString receives bytes in network order from memcpy
    // 192.168.1.1 in network order = 0x0101A8C0
    uint32_t ip;
    uint8_t bytes[] = {192, 168, 1, 1};
    std::memcpy(&ip, bytes, 4);
    EXPECT_EQ(PacketParser::ipToString(ip), "192.168.1.1");
}

// ============================================================
// Test 5: Non-IPv4 EtherType packet parses Ethernet but skips IP
// ============================================================
TEST(PacketParserTest, ARPPacketParsesEthernetOnly) {
    std::vector<uint8_t> buf(14, 0x00);
    // Set EtherType = ARP (0x0806)
    buf[12] = 0x08; buf[13] = 0x06;
    // Pad to something valid
    buf.resize(14 + 28, 0x00);

    RawPacket raw;
    raw.header = {0, 0, (uint32_t)buf.size(), (uint32_t)buf.size()};
    raw.data   = buf;

    ParsedPacket parsed;
    ASSERT_TRUE(PacketParser::parse(raw, parsed));

    EXPECT_EQ(parsed.ether_type, 0x0806u);  // ARP
    EXPECT_FALSE(parsed.has_ip);
    EXPECT_FALSE(parsed.has_tcp);
}