// C entry points of the MeCab wasm module (web/src/mecab.mjs calls them with ccall).
// glue_parse returns MeCab's own buffer (mecab_sparse_tostr): valid until the next call.
#include "mecab.h"

extern "C" {
mecab_t* glue_new(const char* arg) { return mecab_new2(arg); }
const char* glue_parse(mecab_t* m, const char* text) {
  const char* r = mecab_sparse_tostr(m, text);
  return r ? r : "";
}
const char* glue_charset(mecab_t* m) {
  const mecab_dictionary_info_t* d = mecab_dictionary_info(m);
  return d && d->charset ? d->charset : "";
}
const char* glue_error(mecab_t* m) { return mecab_strerror(m); }
}
