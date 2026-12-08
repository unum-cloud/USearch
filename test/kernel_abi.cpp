/**
 *  @file test/kernel_abi.cpp
 *  @author Ash Vardanian
 *  @date November 8, 2026
 *  @brief The Linux kernel ABI mirrors of @c nvme_device.hpp, checked against the kernel's own
 *      spelling where the build's headers have it.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `offsetof`

#include <linux/io_uring.h>
#include <linux/nvme_ioctl.h>
#include <sys/stat.h> // `struct statx`

#include "usearch/utilities/nvme_device.hpp"

namespace util = unum::usearch::utilities;

static_assert(util::linux_uring_entry_fixed_file_k == IOSQE_FIXED_FILE,
              "The kernel reads the fixed-file flag by value, so ours must match its bit");
static_assert(util::linux_nvme_ioctl_id_k == NVME_IOCTL_ID,
              "The kernel dispatches the NVMe ioctl by number, so ours must match it");

static_assert(sizeof(util::linux_uring_params_t) == sizeof(struct io_uring_params),
              "The kernel reads io_uring_params by layout, so our mirror must match its size");
static_assert(offsetof(util::linux_uring_params_t, cq_off) == offsetof(struct io_uring_params, cq_off),
              "The kernel reads io_uring_params by layout, so the completion offsets must sit where it writes them");
static_assert(sizeof(util::linux_uring_sqe_t) == sizeof(struct io_uring_sqe),
              "The kernel reads submission entries by layout, so our mirror must match its size");
static_assert(offsetof(util::linux_uring_sqe_t, user_data) == offsetof(struct io_uring_sqe, user_data),
              "Completions echo user_data, so our mirror must place it where the kernel reads it");
static_assert(sizeof(util::linux_uring_cqe_t) == sizeof(struct io_uring_cqe),
              "The kernel writes completions by layout, so our mirror must match its size");
static_assert(sizeof(util::linux_uring_rsrc_update_t) == sizeof(struct io_uring_rsrc_update),
              "The kernel reads resource updates by layout, so our mirror must match its size");
static_assert(sizeof(util::linux_nvme_passthru_cmd_t) == sizeof(struct nvme_passthru_cmd),
              "The kernel reads NVMe ioctl commands by layout, so our mirror must match its size");

#if defined(IORING_URING_CMD_FIXED) // Linux 6.1 headers also spell the SQE128 command fields
static_assert(offsetof(util::linux_uring_sqe128_t, cmd_op) == offsetof(struct io_uring_sqe, cmd_op),
              "The kernel reads the passthrough opcode by layout, so our mirror must place it there");
static_assert(offsetof(util::linux_uring_sqe128_t, uring_cmd_flags) == offsetof(struct io_uring_sqe, uring_cmd_flags),
              "The kernel reads the passthrough flags by layout, so our mirror must place them there");
static_assert(offsetof(util::linux_uring_sqe128_t, cmd) == offsetof(struct io_uring_sqe, cmd),
              "The kernel reads the passthrough command by layout, so our mirror must place it there");
#endif

#if defined(NVME_URING_CMD_IO)
static_assert(sizeof(util::linux_nvme_uring_cmd_t) == sizeof(struct nvme_uring_cmd),
              "The kernel reads NVMe passthrough commands by layout, so our mirror must match its size");
#endif

#if defined(STATX_DIOALIGN)
static_assert(offsetof(util::linux_statx_t, dio_offset_align) == offsetof(struct statx, stx_dio_offset_align),
              "The kernel writes the direct I/O alignment by layout, so our mirror must place it there");
#endif
