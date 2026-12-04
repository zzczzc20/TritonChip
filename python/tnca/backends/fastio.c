/* The board's two hot register sequences, without the interpreter between
 * their bus accesses.
 *
 * Nothing here knows more about the device than python/tnca/backends/u50.py
 * does: the same registers are written in the same order, every payload word
 * is still acknowledged before the next one is sent, and the response is
 * still read as one consistent set. What changes is who makes the calls. A
 * launch is about fifty 32-bit XRT accesses and a code upload five per word;
 * made from Python each one costs an interpreter round trip and, with the
 * submitting thread running, a wait for the interpreter lock. Made from one
 * foreign call they cost what XRT costs, and the lock is free for the thread
 * that is preparing the next launch.
 *
 * The two XRT entry points are passed in as addresses, so this file links
 * against nothing and is built with the host's C compiler on first use.
 */
#define _GNU_SOURCE
#include <stddef.h>
#include <stdint.h>
#include <time.h>

typedef int (*reg_read_fn)(void *handle, uint32_t ip, uint32_t offset, uint32_t *data);
typedef int (*reg_write_fn)(void *handle, uint32_t ip, uint32_t offset, uint32_t data);

typedef struct {
    void *handle;
    uint32_t ip;
    reg_read_fn rd;
    reg_write_fn wr;
} tnca_io;

enum { R_REQ_SEQ = 0x00, R_DOORBELL = 0x48, R_RSP_SEQ = 0x50, R_RSP_STATUS = 0x58,
       R_RSP_R0 = 0x60, R_RSP_R1 = 0x68, R_HOST_ADDR = 0x70, R_HOST_DATA = 0x78,
       R_HOST_CTRL = 0x88, R_HOST_STATUS = 0x90, R_AXI_STAT = 0xB8,
       R_TS_START = 0xE8, R_TS_END = 0xF0, R_TS_SEQ = 0xF8 };
enum { CTRL_WE = 1, CTRL_START = 2, ST_BUSY = 1, ST_VALID = 2, ST_REFUSED = 4 };

/* Return codes. Negative values are never a device status. */
enum { TNCA_OK = 0, TNCA_BUS = -1, TNCA_TIMEOUT = -2, TNCA_UNSTABLE = -3, TNCA_AHEAD = -4,
       TNCA_NOT_ACKNOWLEDGED = -5 };

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void pause_for(double seconds) {
    struct timespec t;
    t.tv_sec = (time_t)seconds;
    t.tv_nsec = (long)((seconds - (double)t.tv_sec) * 1e9);
    nanosleep(&t, 0);
}

/* Low half first: the high-half write is what completes a register write. */
static int w64(const tnca_io *io, uint32_t offset, uint64_t value) {
    if (io->wr(io->handle, io->ip, offset, (uint32_t)value)) return TNCA_BUS;
    if (io->wr(io->handle, io->ip, offset + 4, (uint32_t)(value >> 32))) return TNCA_BUS;
    return TNCA_OK;
}

static int r64(const tnca_io *io, uint32_t offset, uint64_t *value) {
    uint32_t lo = 0, hi = 0;
    if (io->rd(io->handle, io->ip, offset, &lo)) return TNCA_BUS;
    if (io->rd(io->handle, io->ip, offset + 4, &hi)) return TNCA_BUS;
    *value = (uint64_t)lo | ((uint64_t)hi << 32);
    return TNCA_OK;
}

/* Words through the auto-incrementing payload window, each acknowledged
 * before the next. Returns the number of words the device accepted; *status
 * holds the last window status (the failing one when the count is short) and
 * *rc says why a short count is short. */
int64_t tnca_window_write(const tnca_io *io, uint64_t addr, const uint64_t *words, uint64_t count,
                          double spin, double timeout, uint32_t *status, int *rc) {
    uint64_t i;
    *rc = TNCA_OK;
    *status = 0;
    if (!count) return 0;
    if ((*rc = w64(io, R_HOST_ADDR, addr))) return 0;
    for (i = 0; i < count; i++) {
        uint32_t st = 0;
        double start = 0.0;
        if ((*rc = w64(io, R_HOST_DATA, words[i]))) return (int64_t)i;
        if ((*rc = w64(io, R_HOST_CTRL, CTRL_START | CTRL_WE))) return (int64_t)i;
        for (;;) {
            if (io->rd(io->handle, io->ip, R_HOST_STATUS, &st)) { *rc = TNCA_BUS; return (int64_t)i; }
            if (!(st & ST_BUSY)) break;
            if (start == 0.0) start = now();
            else {
                double waited = now() - start;
                if (waited > timeout) { *status = st; *rc = TNCA_TIMEOUT; return (int64_t)i; }
                if (waited > spin) pause_for(50e-6);
            }
        }
        *status = st;
        if ((st & ST_REFUSED) || !(st & ST_VALID)) { *rc = TNCA_NOT_ACKNOWLEDGED; return (int64_t)i; }
    }
    return (int64_t)count;
}

typedef struct {
    uint64_t seq, status, r0, r1;
    uint64_t axi_stat;
    uint64_t ts_start, ts_end, ts_seq;
    uint64_t polls, sleeps;
    double wait_seconds;
} tnca_reply;

/* One request: the descriptor registers the caller says have changed, the
 * sequence, the doorbell, the wait, the consistent response read, and (for a
 * launch) the fault flags and timestamps the Python path read afterwards.
 *
 * flags bit 0: read R_AXI_STAT after the response
 * flags bit 1: read the launch timestamps (start, end, sequence, sequence)
 */
int tnca_request(const tnca_io *io, uint64_t seq, const uint32_t *offsets, const uint64_t *values,
                 int registers, double spin, double max_pause, double timeout, int flags,
                 tnca_reply *out) {
    int i, rc;
    double start, pause = 20e-6;
    uint32_t want = (uint32_t)seq, got = 0;
    out->polls = out->sleeps = 0;
    /* The sequence first: the device's rule is req_seq > served, and a ring
     * that met the previous number would be dropped or served half-written. */
    if ((rc = w64(io, R_REQ_SEQ, seq))) return rc;
    for (i = 0; i < registers; i++)
        if ((rc = w64(io, offsets[i], values[i]))) return rc;
    if ((rc = w64(io, R_DOORBELL, 1))) return rc;
    start = now();
    for (;;) {
        double waited;
        out->polls++;
        if (io->rd(io->handle, io->ip, R_RSP_SEQ, &got)) return TNCA_BUS;
        if (got == want) {
            /* The response is published once, with its sequence, and nothing
             * rewrites it until another request is admitted: fields read
             * between two reads of the same sequence belong to it. The poll
             * above was the first of the two. */
            uint32_t status = 0;
            uint64_t after = 0;
            if (io->rd(io->handle, io->ip, R_RSP_STATUS, &status)) return TNCA_BUS;
            if ((rc = r64(io, R_RSP_R0, &out->r0))) return rc;
            if ((rc = r64(io, R_RSP_R1, &out->r1))) return rc;
            if ((rc = r64(io, R_RSP_SEQ, &after))) return rc;
            if (after > seq) return TNCA_AHEAD;
            if (after == seq) {
                out->seq = after;
                out->status = status & 0xF;
                out->wait_seconds = now() - start;
                goto answered;
            }
            /* a sequence whose low half matches and whose high half does not
             * (the cleared register, when this sequence's low half is zero) */
        }
        waited = now() - start;
        if (waited < spin) continue;
        if (waited > timeout) return TNCA_TIMEOUT;
        pause_for(pause);
        out->sleeps++;
        pause = pause * 2 < max_pause ? pause * 2 : max_pause;
    }
answered:
    out->axi_stat = 0;
    out->ts_start = out->ts_end = out->ts_seq = 0;
    if (flags & 1) {
        /* The sticky fault flags are bits 0 and 2. */
        uint32_t stat = 0;
        if (io->rd(io->handle, io->ip, R_AXI_STAT, &stat)) return TNCA_BUS;
        out->axi_stat = stat;
    }
    if (flags & 2) {
        /* The launch sequence register is cleared when a launch is admitted
         * and written with the end stamp when it completes, so a sequence
         * read after the two stamps that equals this request's vouches for
         * both. The caller compares it. */
        if ((rc = r64(io, R_TS_START, &out->ts_start))) return rc;
        if ((rc = r64(io, R_TS_END, &out->ts_end))) return rc;
        if ((rc = r64(io, R_TS_SEQ, &out->ts_seq))) return rc;
    }
    return TNCA_OK;
}

typedef size_t (*bo_write_fn)(void *handle, unsigned int bo, const void *src, size_t size, size_t seek);
typedef int (*bo_sync_fn)(void *handle, unsigned int bo, int direction, size_t size, size_t offset);

/* Several ranges of the AXI window's buffer object, staged and moved by DMA
 * one after another: a striped memory turns one argument block into a range
 * per 4 KiB stripe. `data` holds the ranges' bytes back to back. Returns 0, or
 * the 1-based index of the range that failed (negative when the DMA failed,
 * positive when staging did). */
int tnca_bo_write(bo_write_fn write, bo_sync_fn sync, void *handle, unsigned int bo,
                  const uint64_t *offsets, const uint64_t *sizes, int count, const uint8_t *data) {
    int i;
    for (i = 0; i < count; i++) {
        if (write(handle, bo, data, (size_t)sizes[i], (size_t)offsets[i]) != 0) return i + 1;
        if (sync(handle, bo, 0, (size_t)sizes[i], (size_t)offsets[i]) != 0) return -(i + 1);
        data += sizes[i];
    }
    return 0;
}

/* A list of launches, run back to back without the interpreter between them.
 *
 * A decode step of a whole model is several hundred launches whose kernels,
 * buffers and argument blocks are the same every step. Prepared once (the
 * runtime's Plan), a step is this one call: for each entry the same requests
 * the per-launch path makes, in the same order, each checked before the next.
 *
 *   launch   [hand the argument block's lines to the host, write it by DMA]
 *            (only a block with scratch, which a kernel is promised zeroed),
 *            the launch request (opcode 11), the fault flags and timestamps,
 *            then the read of the busy bit that proves the device idle
 *   code     the words of a kernel into the code store through the register
 *            window, each acknowledged, then the range-check request
 *            (opcode 1) the per-launch path makes after such an upload
 *
 * The list is run `repeat` times. It stops at the first entry the device
 * refuses or faults; `*done` is the number of entries attempted and the return
 * value 1. A transport failure returns its negative code.
 */
enum { R_REQ_OP = 0x08, R_REQ_A0 = 0x10, R_REQ_DEADLINE = 0x40 };
enum { TNCA_ENTRY_LAUNCH = 0, TNCA_ENTRY_CODE = 1, TNCA_ENTRY_WRITE_BLOCK = 1 };
enum { OP_UPLOAD = 1, OP_LAUNCH_GRID = 11, OP_CACHE_HANDOFF = 18 };

typedef struct {
    uint32_t kind, flags;
    uint64_t a[6];                       /* launch: the request's arguments; code: address, first word, words */
    uint64_t handoff_addr, handoff_bytes;
    uint32_t piece_first, piece_count;   /* the argument block's DMA pieces */
} tnca_entry;

typedef struct {
    uint64_t status, r0, r1, axi_stat, ts_start, ts_end;
    double wait_seconds, seconds;
} tnca_entry_result;

typedef struct {
    uint64_t value[8];
    int known[8];
} tnca_shadow;

/* One request through the descriptor shadow: only registers whose value changed are written. */
static int list_request(const tnca_io *io, tnca_shadow *shadow, uint64_t *seq, uint64_t op, const uint64_t *a,
                        int nargs, uint64_t deadline, double spin, double max_pause, double timeout, int flags,
                        tnca_reply *reply) {
    uint32_t offsets[8];
    uint64_t values[8], want[8];
    int i, n = 0, rc;
    want[0] = op;
    for (i = 0; i < 6; i++) want[1 + i] = i < nargs ? a[i] : 0;
    want[7] = deadline;
    for (i = 0; i < 8; i++)
        if (!shadow->known[i] || shadow->value[i] != want[i]) {
            offsets[n] = R_REQ_OP + 8u * (uint32_t)i;
            values[n++] = want[i];
        }
    *seq += 1;
    rc = tnca_request(io, *seq, offsets, values, n, spin, max_pause, timeout, flags, reply);
    if (rc != TNCA_OK) {
        for (i = 0; i < 8; i++) shadow->known[i] = 0;   /* a failed transaction leaves them unknown */
        return rc;
    }
    for (i = 0; i < 8; i++) { shadow->known[i] = 1; shadow->value[i] = want[i]; }
    return TNCA_OK;
}

int tnca_run_list(const tnca_io *io, bo_write_fn write, bo_sync_fn sync, unsigned int bo,
                  uint64_t *seq, uint64_t deadline, const tnca_entry *list, int count, int repeat,
                  const uint64_t *piece_offsets, const uint64_t *piece_sizes, const uint64_t *piece_starts,
                  const uint8_t *piece_data, const uint64_t *code_words,
                  double spin, double max_pause, double timeout, int flags,
                  tnca_entry_result *results, int64_t *done) {
    tnca_shadow shadow;
    tnca_reply reply;
    int r, i, rc;
    uint32_t k;
    for (i = 0; i < 8; i++) shadow.known[i] = 0;
    *done = 0;
    for (r = 0; r < repeat; r++) {
        for (i = 0; i < count; i++) {
            const tnca_entry *e = &list[i];
            tnca_entry_result *out = &results[(int64_t)r * count + i];
            double began = now();
            out->status = out->r0 = out->r1 = out->axi_stat = out->ts_start = out->ts_end = 0;
            out->wait_seconds = 0.0;
            *done += 1;
            if (e->kind == TNCA_ENTRY_CODE) {
                uint32_t status = 0;
                int wrc = 0;
                uint64_t request[2];
                int64_t accepted = tnca_window_write(io, e->a[0], code_words + e->a[1], e->a[2], spin, timeout,
                                                     &status, &wrc);
                if (wrc != TNCA_OK) return wrc;
                if ((uint64_t)accepted != e->a[2]) { out->status = 3; out->seconds = now() - began; return 1; }
                request[0] = e->a[0];
                request[1] = e->a[2];
                if ((rc = list_request(io, &shadow, seq, OP_UPLOAD, request, 2, deadline, spin, max_pause, timeout,
                                       0, &reply))) return rc;
                out->status = reply.status;
                out->seconds = now() - began;
                if (reply.status != 0) return 1;
                continue;
            }
            if (e->flags & TNCA_ENTRY_WRITE_BLOCK) {
                uint64_t request[2];
                request[0] = e->handoff_addr;
                request[1] = e->handoff_bytes;
                if ((rc = list_request(io, &shadow, seq, OP_CACHE_HANDOFF, request, 2, deadline, spin, max_pause,
                                       timeout, 1, &reply))) return rc;
                if (reply.status != 0 || (reply.axi_stat & 0x5)) {
                    out->status = reply.status ? reply.status : 1;
                    out->axi_stat = reply.axi_stat;
                    out->seconds = now() - began;
                    return 1;
                }
                for (k = 0; k < e->piece_count; k++) {
                    uint32_t p = e->piece_first + k;
                    if (write((void *)io->handle, bo, piece_data + piece_starts[p], (size_t)piece_sizes[p],
                              (size_t)piece_offsets[p]) != 0) return TNCA_BUS;
                    if (sync((void *)io->handle, bo, 0, (size_t)piece_sizes[p], (size_t)piece_offsets[p]) != 0)
                        return TNCA_BUS;
                }
            }
            if ((rc = list_request(io, &shadow, seq, OP_LAUNCH_GRID, e->a, 6, deadline, spin, max_pause, timeout,
                                   flags, &reply))) return rc;
            out->status = reply.status;
            out->r0 = reply.r0;
            out->r1 = reply.r1;
            out->axi_stat = reply.axi_stat;
            out->ts_start = reply.ts_start;
            out->ts_end = reply.ts_end;
            out->wait_seconds = reply.wait_seconds;
            if ((flags & 2) && reply.status == 0 && reply.ts_seq != *seq) return TNCA_UNSTABLE;
            if (reply.status != 0 || (reply.axi_stat & 0x5)) { out->seconds = now() - began; return 1; }
            {
                /* Idle, read from the device: the busy bit is the negation of the next request's admission. */
                double start = now(), pause = 20e-6;
                for (;;) {
                    uint32_t busy = 0;
                    double waited;
                    if (io->rd(io->handle, io->ip, R_DOORBELL, &busy)) return TNCA_BUS;
                    if (!(busy & 1)) break;
                    waited = now() - start;
                    if (waited < spin) continue;
                    if (waited > timeout) return TNCA_TIMEOUT;
                    pause_for(pause);
                    pause = pause * 2 < max_pause ? pause * 2 : max_pause;
                }
            }
            out->seconds = now() - began;
        }
    }
    return TNCA_OK;
}

/* Calibration: n 32-bit reads of one register, in seconds. */
double tnca_read_cost(const tnca_io *io, uint32_t offset, uint64_t n) {
    uint64_t i;
    uint32_t value = 0;
    double start = now();
    for (i = 0; i < n; i++)
        if (io->rd(io->handle, io->ip, offset, &value)) return -1.0;
    return now() - start;
}
