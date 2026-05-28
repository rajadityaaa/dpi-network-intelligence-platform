#include <gtest/gtest.h>
#include "sni_extractor.h"
#include <vector>
#include <cstring>

using namespace DPI;

// ============================================================
// Helper: build a minimal TLS Client Hello with a given SNI
// ============================================================
static std::vector<uint8_t> makeTLSClientHello(const std::string& sni) {
    // SNI extension payload:
    //   SNI list length  (2 bytes)
    //   SNI type         (1 byte = 0x00)
    //   SNI name length  (2 bytes)
    //   SNI name         (N bytes)
    uint16_t sni_len         = static_cast<uint16_t>(sni.size());
    uint16_t sni_list_len    = 1 + 2 + sni_len;       // type + len + name
    uint16_t ext_data_len    = 2 + sni_list_len;       // list_len field + list

    // Extension:
    //   type   (2 bytes = 0x0000)
    //   length (2 bytes)
    //   data
    uint16_t ext_total = 4 + ext_data_len;

    // Extensions block:
    //   extensions length (2 bytes)
    //   extension entries
    uint16_t exts_block_len = ext_total;

    // Client Hello body (before extensions):
    //   client version (2)
    //   random         (32)
    //   session id len (1) + session id (0)
    //   cipher suites len (2) + 2 cipher suites (4)
    //   compression methods len (1) + method (1)
    //   extensions length (2) + extensions
    size_t hello_body_len =
        2 + 32 + 1 + 2 + 4 + 1 + 1 + 2 + exts_block_len;

    // Handshake header:
    //   type   (1 byte = 0x01)
    //   length (3 bytes)
    // TLS record header:
    //   content type (1 byte = 0x16)
    //   version      (2 bytes = 0x0303)
    //   length       (2 bytes)

    size_t handshake_len = hello_body_len;
    size_t record_len    = 4 + handshake_len;  // handshake hdr(4) + body

    std::vector<uint8_t> buf;
    buf.reserve(5 + 4 + hello_body_len);

    // TLS record header
    buf.push_back(0x16);                              // Content-Type: Handshake
    buf.push_back(0x03); buf.push_back(0x03);         // TLS 1.2
    buf.push_back((record_len >> 8) & 0xFF);
    buf.push_back( record_len       & 0xFF);

    // Handshake header
    buf.push_back(0x01);                              // Client Hello
    buf.push_back((handshake_len >> 16) & 0xFF);
    buf.push_back((handshake_len >>  8) & 0xFF);
    buf.push_back( handshake_len        & 0xFF);

    // Client version
    buf.push_back(0x03); buf.push_back(0x03);

    // Random (32 bytes)
    for (int i = 0; i < 32; i++) buf.push_back(static_cast<uint8_t>(i));

    // Session ID length = 0
    buf.push_back(0x00);

    // Cipher suites length = 4 (two 2-byte suites)
    buf.push_back(0x00); buf.push_back(0x04);
    buf.push_back(0xC0); buf.push_back(0x2B);  // TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256
    buf.push_back(0xC0); buf.push_back(0x2C);

    // Compression methods length = 1, method = 0 (null)
    buf.push_back(0x01); buf.push_back(0x00);

    // Extensions length
    buf.push_back((exts_block_len >> 8) & 0xFF);
    buf.push_back( exts_block_len       & 0xFF);

    // SNI Extension type = 0x0000
    buf.push_back(0x00); buf.push_back(0x00);
    // Extension data length
    buf.push_back((ext_data_len >> 8) & 0xFF);
    buf.push_back( ext_data_len       & 0xFF);
    // SNI list length
    buf.push_back((sni_list_len >> 8) & 0xFF);
    buf.push_back( sni_list_len       & 0xFF);
    // SNI type = 0x00 (hostname)
    buf.push_back(0x00);
    // SNI name length
    buf.push_back((sni_len >> 8) & 0xFF);
    buf.push_back( sni_len       & 0xFF);
    // SNI name bytes
    for (char c : sni) buf.push_back(static_cast<uint8_t>(c));

    return buf;
}

// ============================================================
// Test 1: Extract SNI from a well-formed TLS Client Hello
// ============================================================
TEST(SNIExtractorTest, ExtractKnownSNI) {
    auto pkt = makeTLSClientHello("www.youtube.com");
    auto result = SNIExtractor::extract(pkt.data(), pkt.size());
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result.value(), "www.youtube.com");
}

// ============================================================
// Test 2: Extract a different hostname
// ============================================================
TEST(SNIExtractorTest, ExtractDifferentSNI) {
    auto pkt = makeTLSClientHello("api.github.com");
    auto result = SNIExtractor::extract(pkt.data(), pkt.size());
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result.value(), "api.github.com");
}

// ============================================================
// Test 3: Non-TLS payload returns nullopt
// ============================================================
TEST(SNIExtractorTest, NonTLSPayloadReturnsNullopt) {
    // Plain HTTP GET request
    const char* http = "GET / HTTP/1.1\r\nHost: example.com\r\n\r\n";
    auto result = SNIExtractor::extract(
        reinterpret_cast<const uint8_t*>(http), strlen(http));
    EXPECT_FALSE(result.has_value());
}

// ============================================================
// Test 4: Empty / too short payload returns nullopt
// ============================================================
TEST(SNIExtractorTest, EmptyPayloadReturnsNullopt) {
    std::vector<uint8_t> empty;
    EXPECT_FALSE(SNIExtractor::extract(empty.data(), 0).has_value());

    std::vector<uint8_t> tiny = {0x16, 0x03};  // only 2 bytes
    EXPECT_FALSE(SNIExtractor::extract(tiny.data(), tiny.size()).has_value());
}

// ============================================================
// Test 5: isTLSClientHello correctly identifies valid packet
// ============================================================
TEST(SNIExtractorTest, IsTLSClientHelloDetectsCorrectly) {
    auto valid = makeTLSClientHello("example.com");
    EXPECT_TRUE(SNIExtractor::isTLSClientHello(valid.data(), valid.size()));

    // Wrong content type
    std::vector<uint8_t> bad = valid;
    bad[0] = 0x17;  // Application Data, not Handshake
    EXPECT_FALSE(SNIExtractor::isTLSClientHello(bad.data(), bad.size()));

    // Wrong handshake type
    std::vector<uint8_t> bad2 = valid;
    bad2[5] = 0x02;  // Server Hello, not Client Hello
    EXPECT_FALSE(SNIExtractor::isTLSClientHello(bad2.data(), bad2.size()));
}

// ============================================================
// HTTP Host Extractor tests
// ============================================================
TEST(HTTPHostExtractorTest, ExtractHostHeader) {
    const char* req = "GET /index.html HTTP/1.1\r\nHost: www.example.com\r\nConnection: keep-alive\r\n\r\n";
    auto result = HTTPHostExtractor::extract(
        reinterpret_cast<const uint8_t*>(req), strlen(req));
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result.value(), "www.example.com");
}

TEST(HTTPHostExtractorTest, ExtractHostWithPort) {
    const char* req = "POST /api HTTP/1.1\r\nHost: api.example.com:8080\r\n\r\n";
    auto result = HTTPHostExtractor::extract(
        reinterpret_cast<const uint8_t*>(req), strlen(req));
    ASSERT_TRUE(result.has_value());
    // Port should be stripped
    EXPECT_EQ(result.value(), "api.example.com");
}

TEST(HTTPHostExtractorTest, NonHTTPReturnsNullopt) {
    const char* data = "SSH-2.0-OpenSSH_8.9\r\n";
    auto result = HTTPHostExtractor::extract(
        reinterpret_cast<const uint8_t*>(data), strlen(data));
    EXPECT_FALSE(result.has_value());
}