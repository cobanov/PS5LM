// Host check for activity.cpp, with payloads llama-server sent:
//   c++ -std=c++20 -O1 -Ithird_party/llama.cpp/vendor ps5/app/activity_test.cpp ps5/app/activity.cpp
//       ps5/app/stats.cpp ps5/app/storage.cpp -o build/activity_test -pthread && build/activity_test
// SPDX-License-Identifier: GPL-3.0-or-later
#include "stats.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

extern "C" {
void ps5lm_activity_begin(int id, const char * method, const char * path, const char * remote, const char * body,
                          size_t body_len);
void ps5lm_activity_data(int id, const char * data, size_t len);
void ps5lm_activity_end(int id, int status);
}

namespace {

int g_failed = 0;

// One request through the hooks, its answer in pieces of `chunk` bytes, as a
// stream arrives; what the Home feed would show.
ps5lm::Exchange run(ps5lm::StatsCollector & stats, int id, const char * path, const std::string & body,
                    const std::string & answer, size_t chunk) {
    ps5lm_activity_begin(id, "POST", path, "192.168.1.24", body.data(), body.size());
    for (size_t at = 0; at < answer.size(); at += chunk) {
        const std::string piece = answer.substr(at, chunk);
        ps5lm_activity_data(id, piece.data(), piece.size());
    }
    ps5lm_activity_end(id, 200);
    for (const auto & e : stats.snapshot().activity) {
        if (e.id == id) {
            return e;
        }
    }
    return {};
}

void expect(const ps5lm::Exchange & e, const char * asked, const char * answered) {
    if (e.asked != asked || e.answered != answered || e.status != 200) {
        std::printf("FAIL %s\n  asked:    \"%s\" (want \"%s\")\n  answered: \"%s\" (want \"%s\")\n", e.path.c_str(),
                    e.asked.c_str(), asked, e.answered.c_str(), answered);
        ++g_failed;
    }
}

}  // namespace

// What http_get sends to a server on this machine; its key is for the port `key_port`
// away from that server's.
std::string request_with_key(const std::string & key, int key_port) {
    const int   listener = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr     = {};
    socklen_t   len      = sizeof(addr);
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listener, (sockaddr *) &addr, len) != 0 || listen(listener, 1) != 0 ||
        getsockname(listener, (sockaddr *) &addr, &len) != 0) {
        return "no server";
    }
    std::string got;
    std::thread server([&] {
        const int fd = accept(listener, nullptr, nullptr);
        char      buf[1024];
        for (ssize_t n; got.find("\r\n\r\n") == std::string::npos && (n = recv(fd, buf, sizeof(buf), 0)) > 0;) {
            got.append(buf, (size_t) n);
        }
        const std::string answer = "HTTP/1.0 200 OK\r\n\r\nfine";
        send(fd, answer.data(), answer.size(), 0);
        close(fd);
    });
    const int port = ntohs(addr.sin_port);
    ps5lm::set_server_key(port + key_port, key);
    const std::string body = ps5lm::http_get(port, "/metrics");
    server.join();
    close(listener);
    ps5lm::set_server_key(0, "");
    return body == "fine" ? got : "no answer";
}

int main() {
    ps5lm::StatsCollector stats;
    ps5lm::set_activity_sink(&stats);

    // OpenAI Responses, whole.
    expect(run(stats, 1, "/v1/responses", R"({"input":"Say hi in one word.","max_output_tokens":30})",
               R"({"object":"response","status":"completed","output":[{"content":[{"type":"output_text","annotations":[],)"
               R"("logprobs":[],"text":"Hi."}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}]})", 1 << 20),
           "Say hi in one word.", "Hi.");

    // OpenAI Responses, streamed: the deltas once, not again from the closing events.
    const std::string sse =
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n"
        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"content\":[],\"id\":\"msg_1\",\"role\":\"assistant\",\"status\":\"in_progress\",\"type\":\"message\"}}\n\n"
        "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"msg_1\",\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n"
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"One\"}\n\n"
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\", two\"}\n\n"
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\", three.\"}\n\n"
        "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg_1\",\"text\":\"One, two, three.\"}\n\n"
        "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"msg_1\",\"part\":{\"type\":\"output_text\",\"text\":\"One, two, three.\"}}\n\n"
        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"One, two, three.\"}],\"role\":\"assistant\"}}\n\n"
        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"One, two, three.\"}],\"role\":\"assistant\"}]}}\n\n";
    const std::string items = R"({"input":[{"role":"user","content":[{"type":"input_text","text":"Count to three."}]}],"stream":true})";
    expect(run(stats, 2, "/v1/responses", items, sse, 37), "Count to three.", "One, two, three.");
    expect(run(stats, 3, "/v1/responses", items, sse, 1 << 20), "Count to three.", "One, two, three.");

    // Chat Completions and Anthropic Messages, as before.
    expect(run(stats, 4, "/v1/chat/completions", R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello?"}],"stream":true})",
               "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo!\"}}]}\n\ndata: [DONE]\n\n", 11),
           "Hello?", "Hello!");
    expect(run(stats, 5, "/v1/messages", R"({"messages":[{"role":"user","content":[{"type":"text","text":"Hi Claude"}]}],"stream":true})",
               "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi \"}}\n\n"
               "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"there\"}}\n\n", 5),
           "Hi Claude", "Hi there");

    // Fields of a type no client should send: nothing thrown into the server's thread.
    expect(run(stats, 901, "/v1/chat/completions", R"({"messages":[{"role":null,"content":"a"},{"role":"user","content":[7,{"type":null},{"type":"text","text":"b"}]}]})",
               R"({"error":{"message":null,"code":400}})", 1 << 20),
           "b", R"(Error: {"message":null,"code":400})");
    expect(run(stats, 902, "/v1/messages", R"({"messages":[{"role":"user","content":"c"}]})",
               "data: {\"type\":3,\"object\":4}\n\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":null}}\n\n", 1 << 20),
           "c", "");

    // A stream that opens with a keep-alive comment, whole events and cut anywhere.
    const std::string late = ":\n\n:\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"One\"}}]}\n\n"
                             "data: {\"choices\":[{\"delta\":{\"content\":\" two\"}}]}\n\ndata: [DONE]\n\n";
    for (size_t chunk : { (size_t) 1 << 20, (size_t) 3, (size_t) 1 }) {
        expect(run(stats, 910 + (int) (chunk % 7), "/v1/chat/completions", R"({"messages":[{"role":"user","content":"count"}],"stream":true})", late, chunk),
               "count", "One two");
    }

    // The app's own requests carry the key of its server, and only there: the other port
    // it asks is ps5-exporter's.
    const std::string plain = "GET /metrics HTTP/1.0\r\nHost: localhost\r\n";
    if (request_with_key("s3cret", 0) != plain + "Authorization: Bearer s3cret\r\n\r\n" ||
        request_with_key("s3cret", 1) != plain + "\r\n" || request_with_key("", 0) != plain + "\r\n") {
        std::printf("FAIL the key in the app's own requests\n");
        ++g_failed;
    }

    std::printf(g_failed ? "activity_test: %d failed\n" : "activity_test: all passed\n", g_failed);
    return g_failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
