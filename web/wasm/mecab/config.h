/* config.h for the wasm build of MeCab 0.996 (what configure would write on Linux,
   without mmap, iconv and threads: the dictionary is read into memory, it is UTF-8,
   and the page calls MeCab from one thread). */
#define PACKAGE "mecab"
#define VERSION "0.996"
#define MECAB_DEFAULT_RC "/mecab/mecabrc"
#define HAVE_DIRENT_H 1
#define HAVE_FCNTL_H 1
#define HAVE_STDINT_H 1
#define HAVE_STRING_H 1
#define HAVE_SYS_STAT_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_UNISTD_H 1
#define HAVE_GETENV 1
