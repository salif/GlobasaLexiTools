# MeCab 0.996 as a WebAssembly module for the jpn->qgb front end (tokenize.py).
# A module of its own, not part of the multicall binary: the page keeps one instance
# with the dictionary loaded, while the Apertium tools get a fresh instance per call.
# Built by web/build_wasm.sh from taku910/mecab at the 0.996 release (svn trunk@134).
cmake_minimum_required(VERSION 3.16)
project(mecab_wasm CXX)

set(SRC "" CACHE PATH "folder holding the checked-out sources")
set(M ${SRC}/mecab/mecab/src)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fwasm-exceptions -O2 -w")
add_definitions(-DHAVE_CONFIG_H -DDIC_VERSION=102)
include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${M})

# libmecab_la_SOURCES of mecab/src/Makefile.am (the .cpp files)
set(LIB viterbi tagger utils eval iconv_utils dictionary_rewriter dictionary_generator
    dictionary_compiler context_id connector nbest_generator writer string_buffer param
    tokenizer char_property dictionary feature_index lbfgs learner_tagger learner libmecab)
set(SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/glue.cc)
foreach(n ${LIB})
  list(APPEND SOURCES ${M}/${n}.cpp)
endforeach()

add_executable(mecab ${SOURCES})
set_target_properties(mecab PROPERTIES SUFFIX ".mjs")
target_link_options(mecab PRIVATE -fwasm-exceptions -O2
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createMecab
  -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sFORCE_FILESYSTEM=1
  -sEXIT_RUNTIME=0 -sINVOKE_RUN=0
  "-sEXPORTED_FUNCTIONS=['_glue_new','_glue_parse','_glue_charset','_glue_error','_malloc','_free']"
  "-sEXPORTED_RUNTIME_METHODS=['FS','UTF8ToString','HEAPU8']")
