#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/types.h>
static void *(*real_mmap)(void*, size_t, int, int, int, off_t);
void *mmap(void *a, size_t l, int p, int f, int fd, off_t o) {
  if (!real_mmap) real_mmap = dlsym(RTLD_NEXT, "mmap");
  return real_mmap(a, l, p, f & ~MAP_LOCKED, fd, o);
}
void *mmap64(void *a, size_t l, int p, int f, int fd, off_t o) { return mmap(a, l, p, f, fd, o); }
