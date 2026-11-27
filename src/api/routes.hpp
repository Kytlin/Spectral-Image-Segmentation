#pragma once

#include <cstddef>

namespace httplib {
class Server;
}

namespace seg::db {
class Database;
}

namespace seg {
class GraphCache;
}

namespace seg::api {

class JobLimiter;

struct ApiLimits {
    std::size_t max_upload_bytes = 20u << 20;
    long max_image_pixels = 40'000'000;
    int min_image_side = 16;
};

// Registers the /api routes and JSON error handlers; db, cache and jobs must outlive server.
// jobs bounds concurrent segmentations (POST /api/runs/{id}/results) only.
void register_routes(httplib::Server& server, db::Database& db, GraphCache& cache, JobLimiter& jobs,
                     const ApiLimits& limits);

}  // namespace seg::api
