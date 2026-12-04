// xrt_compat.cpp: the shim-level XRT calls python/tnca/backends/u50.py makes, on XRT's
// native C++ API.
//
// Up to XRT 2.16 (2023.2, the U50 and U280 hosts) libxrt_core.so exports xclOpen,
// xclOpenContext, xclAllocBO and the rest of deprecated/xrt.h, and the backend calls them
// through ctypes. XRT 2.18 (2024.2, the U55C host) exports only xclRegRead and xclRegWrite
// of that set, and its Python module binds no register access at all. This file gives the
// same calls, with the same signatures and return conventions, on xrt::device, xrt::ip and
// xrt::bo, under tnca_-prefixed names so that nothing here can stand in for a symbol of
// XRT's own. xrt_compat.py builds it with the host's C++ compiler and hands the functions
// to the backend under the names it already uses; fastio.c takes them as function pointers
// and needs no change either.
//
// What differs from the shim, on purpose:
//   * The device is opened by the PCI address behind /sys/class/drm/renderD<128 + index>,
//     the node the backend reads the loaded image's uuid from, so both name one card on a
//     host that has several.
//   * A context is refused unless the uuid given is the uuid the device reports.
//   * The native API takes an IP's layout from an image this process has named to the
//     device, where the shim asked the driver. tnca_xrt_register_xclbin names the file
//     (metadata only: it never programs the card) and must precede the first context.
// No call throws: a failure is a return value, and its text is tnca_xrt_error().
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_uuid.h"
#if __has_include("xrt/experimental/xrt_xclbin.h")
#include "xrt/experimental/xrt_xclbin.h"
#else
#include "experimental/xrt_xclbin.h"
#endif
#if __has_include("xrt/experimental/xrt_ip.h")
#include "xrt/experimental/xrt_ip.h"
#else
#include "experimental/xrt_ip.h"
#endif

namespace {

struct Handle {
    xrt::device device;
    std::string bdf;
    std::vector<std::string> names;          // index -> "kernel:instance"
    std::map<unsigned, xrt::ip> ips;         // open contexts
    std::map<unsigned, xrt::bo> bos;
    unsigned next_bo = 1;
};

thread_local std::string last_error;

int fail(int code, const std::string& text) {
    last_error = text;
    std::fprintf(stderr, "tnca xrt_compat: %s\n", text.c_str());
    return code;
}

// "0000:5a:00.1" from /sys/class/drm/renderD<128 + index>/device, or empty.
std::string render_node_bdf(unsigned index) {
    char link[64], resolved[PATH_MAX];
    std::snprintf(link, sizeof link, "/sys/class/drm/renderD%u/device", 128 + index);
    if (!realpath(link, resolved)) return {};
    const char* slash = std::strrchr(resolved, '/');
    return slash ? std::string(slash + 1) : std::string();
}

// xclIPName2Index takes "kernel:instance"; xrt::ip takes "kernel:{instance}".
std::string ip_name(const std::string& name) {
    auto colon = name.find(':');
    if (colon == std::string::npos || name.find('{') != std::string::npos) return name;
    return name.substr(0, colon + 1) + "{" + name.substr(colon + 1) + "}";
}

struct BOProperties {                        // deprecated/xrt.h: struct xclBOProperties
    uint32_t handle;
    uint32_t flags;
    uint64_t size;
    uint64_t paddr;
    int reserved;
};

}  // namespace

extern "C" {

const char* tnca_xrt_error() { return last_error.c_str(); }

void* tnca_xclOpen(unsigned index, const char*, int) {
    try {
        auto bdf = render_node_bdf(index);
        if (bdf.empty()) {
            fail(-ENODEV, "no PCI device behind /sys/class/drm/renderD" + std::to_string(128 + index));
            return nullptr;
        }
        auto handle = std::make_unique<Handle>();
        handle->device = xrt::device(bdf);
        handle->bdf = bdf;
        return handle.release();
    } catch (const std::exception& error) {
        fail(-ENODEV, std::string("xrt::device: ") + error.what());
        return nullptr;
    }
}

void tnca_xclClose(void* opaque) {
    try {
        delete static_cast<Handle*>(opaque);  // contexts and buffers go with it
    } catch (...) {
    }
}

// Tell the device object which image file describes what the card runs. Reads the file's
// metadata; the card is not touched. Refused when the file is not the loaded image.
int tnca_xrt_register_xclbin(void* opaque, const char* path) {
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle || !path) return fail(-EINVAL, "register_xclbin: no device or no path");
    try {
        xrt::xclbin image{std::string(path)};
        auto loaded = handle->device.get_xclbin_uuid();
        if (image.get_uuid() != loaded)
            return fail(-EINVAL, std::string("register_xclbin: ") + path + " is " + image.get_uuid().to_string() +
                                 ", " + handle->bdf + " runs " + loaded.to_string());
        handle->device.register_xclbin(image);
        return 0;
    } catch (const std::exception& error) {
        return fail(-EINVAL, std::string("register_xclbin ") + path + ": " + error.what());
    }
}

int tnca_xclIPName2Index(void* opaque, const char* name) {
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle || !name) return fail(-EINVAL, "xclIPName2Index: no device or no name");
    for (size_t i = 0; i < handle->names.size(); ++i)
        if (handle->names[i] == name) return static_cast<int>(i);
    handle->names.emplace_back(name);
    return static_cast<int>(handle->names.size() - 1);
}

int tnca_xclOpenContext(void* opaque, const unsigned char* uuid, unsigned ip, bool) {
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle || !uuid || ip >= handle->names.size()) return fail(-EINVAL, "xclOpenContext: bad argument");
    try {
        xrt::uuid wanted(uuid);
        auto loaded = handle->device.get_xclbin_uuid();
        if (loaded != wanted)
            return fail(-EINVAL, "xclOpenContext: " + handle->bdf + " runs " + loaded.to_string() +
                                 ", not " + wanted.to_string());
        handle->ips.erase(ip);
        handle->ips.emplace(ip, xrt::ip(handle->device, loaded, ip_name(handle->names[ip])));
        return 0;
    } catch (const std::exception& error) {
        return fail(-EBUSY, std::string("xrt::ip ") + ip_name(handle->names[ip]) + ": " + error.what());
    }
}

int tnca_xclCloseContext(void* opaque, const unsigned char*, unsigned ip) {
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle) return -EINVAL;
    try {
        handle->ips.erase(ip);
        return 0;
    } catch (...) {
        return -EIO;
    }
}

int tnca_xclRegRead(void* opaque, uint32_t ip, uint32_t offset, uint32_t* data) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        *data = handle->ips.at(ip).read_register(offset);
        return 0;
    } catch (const std::exception& error) {
        return fail(-EIO, std::string("read_register: ") + error.what());
    }
}

int tnca_xclRegWrite(void* opaque, uint32_t ip, uint32_t offset, uint32_t data) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        handle->ips.at(ip).write_register(offset, data);
        return 0;
    } catch (const std::exception& error) {
        return fail(-EIO, std::string("write_register: ") + error.what());
    }
}

// deprecated/xrt.h: xclAllocBO(handle, size, unused, flags); the flags the backend passes
// are a memory index. Returns a buffer handle, or 0xffffffff (NULLBO).
unsigned tnca_xclAllocBO(void* opaque, size_t size, int, unsigned flags) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        unsigned id = handle->next_bo++;
        handle->bos.emplace(id, xrt::bo(handle->device, size, xrt::bo::flags::normal,
                                        static_cast<xrt::memory_group>(flags)));
        return id;
    } catch (const std::exception& error) {
        fail(-ENOMEM, std::string("xrt::bo: ") + error.what());
        return 0xffffffffu;
    }
}

void tnca_xclFreeBO(void* opaque, unsigned bo) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        if (handle) handle->bos.erase(bo);
    } catch (...) {
    }
}

int tnca_xclGetBOProperties(void* opaque, unsigned bo, BOProperties* properties) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        auto& buffer = handle->bos.at(bo);
        std::memset(properties, 0, sizeof *properties);
        properties->handle = bo;
        properties->size = buffer.size();
        properties->paddr = buffer.address();
        return 0;
    } catch (const std::exception& error) {
        return fail(-EINVAL, std::string("bo properties: ") + error.what());
    }
}

// xclWriteBO / xclReadBO copy to and from the buffer's host backing store; 0 is success.
size_t tnca_xclWriteBO(void* opaque, unsigned bo, const void* source, size_t size, size_t seek) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        handle->bos.at(bo).write(source, size, seek);
        return 0;
    } catch (const std::exception& error) {
        fail(-EIO, std::string("bo write: ") + error.what());
        return static_cast<size_t>(-1);
    }
}

size_t tnca_xclReadBO(void* opaque, unsigned bo, void* destination, size_t size, size_t skip) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        handle->bos.at(bo).read(destination, size, skip);
        return 0;
    } catch (const std::exception& error) {
        fail(-EIO, std::string("bo read: ") + error.what());
        return static_cast<size_t>(-1);
    }
}

// direction 0 moves host to device, 1 device to host (XCL_BO_SYNC_BO_TO_DEVICE / _FROM_DEVICE).
int tnca_xclSyncBO(void* opaque, unsigned bo, int direction, size_t size, size_t offset) {
    auto* handle = static_cast<Handle*>(opaque);
    try {
        handle->bos.at(bo).sync(direction == 0 ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE,
                                size, offset);
        return 0;
    } catch (const std::exception& error) {
        return fail(-EIO, std::string("bo sync: ") + error.what());
    }
}

}  // extern "C"
