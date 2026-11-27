#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#include <unistd.h>

#include "api/job_guard.hpp"
#include "api/routes.hpp"
#include "db/database.hpp"
#include "graph_cache.hpp"

#include <httplib.h>

namespace {

// Write end of the shutdown pipe; the only state the signal handler touches.
int g_stop_fd = -1;

extern "C" void on_stop_signal(int) {
    const char byte = 1;
    [[maybe_unused]] const ssize_t n = write(g_stop_fd, &byte, 1);
}

}  // namespace

int main(int argc, char** argv) {
    std::string host = "0.0.0.0";
    int port = 8080;
    const char* env_db = std::getenv("SEG_DATABASE_URL");
    std::string db_url = env_db ? env_db : "";
    std::size_t db_pool = 4;
    int db_wait_s = 30;
    std::size_t cache_graphs = 8;
    std::size_t cache_mb = 1024;
    std::size_t max_jobs = 2;
    const char* env_web = std::getenv("SEG_WEB_ROOT");
    std::string web_root = env_web ? env_web : "";
    try {
        for (int i = 1; i < argc; i += 2) {
            const std::string arg = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            const std::string v = argv[i + 1];
            if (arg == "--host") host = v;
            else if (arg == "--port") port = std::stoi(v);
            else if (arg == "--db") db_url = v;
            else if (arg == "--db-pool") db_pool = std::stoul(v);
            else if (arg == "--db-wait") db_wait_s = std::stoi(v);
            else if (arg == "--cache-graphs") {
                const long long n = std::stoll(v);
                if (n < 0 || n > 10000) throw std::invalid_argument("--cache-graphs must be in [0, 10000]");
                cache_graphs = static_cast<std::size_t>(n);
            } else if (arg == "--cache-mb") {
                const long long mb = std::stoll(v);
                if (mb < 0 || mb > (1LL << 20)) throw std::invalid_argument("--cache-mb must be in [0, 1048576]");
                cache_mb = static_cast<std::size_t>(mb);
            } else if (arg == "--max-jobs") {
                const long long n = std::stoll(v);
                if (n < 1 || n > 1000) throw std::invalid_argument("--max-jobs must be in [1, 1000]");
                max_jobs = static_cast<std::size_t>(n);
            }
            else if (arg == "--web-root") web_root = v;
            else throw std::invalid_argument("unknown option " + arg);
        }
        if (db_url.empty()) throw std::invalid_argument("no database: pass --db URL or set SEG_DATABASE_URL");
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n"
                  << "usage: seg_server [--host H] [--port P] [--db URL] [--db-pool N] [--db-wait SECONDS]\n"
                     "                  [--cache-graphs N (0 = off)] [--cache-mb MB safety cap] [--web-root DIR]\n"
                     "                  [--max-jobs N concurrent segmentations, default 2]\n";
        return 1;
    }

    const seg::api::ApiLimits limits;
    // OpenCV refuses to decode beyond this, which bounds memory for decompression bombs.
    // Read once on first decode, so it must be set before any thread starts.
    setenv("OPENCV_IO_MAX_IMAGE_PIXELS", std::to_string(limits.max_image_pixels).c_str(), 1);

    // The database may still be starting (e.g. under docker compose), so retry until db_wait_s.
    seg::db::Database db(db_url, db_pool);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(db_wait_s);
    for (;;) {
        try {
            db.migrate();
            break;
        } catch (const seg::db::Unavailable& e) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::cerr << "error: " << e.what() << "\n";
                return 1;
            }
            std::cerr << "waiting for database...\n";
            std::this_thread::sleep_for(std::chrono::seconds(1));
        } catch (const std::exception& e) {
            std::cerr << "error: schema migration failed: " << e.what() << "\n";
            return 1;
        }
    }

    // Self-pipe shutdown: libraries start threads before main, so SIGINT/SIGTERM may land on
    // any thread. The handler only writes a byte; the waiter calls stop(), which is not
    // async-signal-safe.
    int stop_pipe[2];
    if (pipe(stop_pipe) != 0) {
        std::cerr << "error: pipe() failed\n";
        return 1;
    }
    g_stop_fd = stop_pipe[1];
    struct sigaction action{};
    action.sa_handler = on_stop_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);

    seg::GraphCache cache(cache_graphs, cache_mb << 20);
    seg::api::JobLimiter jobs(max_jobs);
    httplib::Server server;
    seg::api::register_routes(server, db, cache, jobs, limits);
    // The built React app, served from the same origin as the API (no CORS needed). Only
    // /assets is a file mount: httplib checks mounts before routes on every GET, so mounting
    // "/" would make each API request look for a file first and let a file shadow a route.
    if (!web_root.empty()) {
        std::ifstream index_file(web_root + "/index.html", std::ios::binary);
        if (!index_file || !server.set_mount_point("/assets", web_root + "/assets")) {
            std::cerr << "error: --web-root " << web_root << " needs index.html and assets/\n";
            return 1;
        }
        const std::string index((std::istreambuf_iterator<char>(index_file)), std::istreambuf_iterator<char>());
        server.Get("/", [index](const httplib::Request&, httplib::Response& res) {
            res.set_content(index, "text/html; charset=utf-8");
        });
    }
    server.set_logger([](const httplib::Request& req, const httplib::Response& res) {
        std::cout << req.method << " " << req.path << " " << res.status << std::endl;
    });

    std::thread waiter([&server, read_fd = stop_pipe[0]] {
        char byte = 0;
        while (read(read_fd, &byte, 1) < 0) {
        }
        server.stop();
    });
    std::cout << "listening on " << host << ":" << port << std::endl;
    const bool ok = server.listen(host, port);
    if (!ok) {
        std::cerr << "error: cannot listen on " << host << ":" << port << "\n";
        on_stop_signal(0);
    }
    waiter.join();
    std::cout << "stopped" << std::endl;
    return ok ? 0 : 1;
}
