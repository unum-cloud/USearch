/**
 *  @file golang/shim.c
 *  @author Ash Vardanian
 *  @date August 16, 2026
 *  @brief The addresses of the Go-side trampolines, taken where C can take them, and the Arrow
 *      releases Go cannot call.
 */
#include "shim.h"

static void usearch_go_admit(usearch_key_t const* keys, usearch_admission_t* admissions, size_t count, void* state) {
    usearchAdmits((usearch_key_t*)keys, admissions, count, state);
}

usearch_predicate_callback_t usearch_go_admits(void) { return &usearch_go_admit; }

usearch_progress_callback_t usearch_go_continues(void) { return &usearchContinues; }

void usearch_go_release_schema(struct ArrowSchema* schema) {
    if (schema->release) schema->release(schema);
}

void usearch_go_release_array(struct ArrowDeviceArray* array) {
    if (array->array.release) array->array.release(&array->array);
}
