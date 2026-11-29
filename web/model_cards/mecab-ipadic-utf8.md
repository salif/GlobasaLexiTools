---
license: other
license_name: ipadic
license_link: https://huggingface.co/Paleos/mecab-ipadic-utf8/blob/main/COPYING
language:
- ja
tags:
- mecab
- ipadic
- japanese
- morphological-analysis
- globasa
- apertium
---

# MeCab IPAdic (UTF-8), compiled, for the browser

This is the **mecab-ipadic 2.7.0-20070801** Japanese dictionary for [MeCab](https://taku910.github.io/mecab/),
encoded in UTF-8 and compiled. The Globasa browser translator runs MeCab 0.996 as WebAssembly
on the Japanese → Globasa (jpn→qgb) Apertium pair, where it segments Japanese text before the
Apertium analyser (apertium-jpn's MeCab front end). The page fetches these files from a pinned
commit of this repo, only when a Japanese mode is chosen.

Nothing in the dictionary was changed. These are the compiled files of the Debian/Ubuntu package
**mecab-ipadic-utf8 2.7.0-20070801+main-3**, the files the desktop pipeline uses, each
gzip-compressed for download. The page unpacks them, and its output is byte-identical to native MeCab.

## Original material

- MeCab and IPAdic home page: <https://taku910.github.io/mecab/>. Its downloads section links the
  original release archives, mecab-ipadic-2.7.0-20070801.tar.gz and mecab-0.996.tar.gz:
  <https://drive.google.com/drive/folders/1-xcDvik4983YEEAOfkWhliDmarfqani_?usp=sharing>
- Source repository of MeCab and IPAdic: <https://github.com/taku910/mecab>. The dictionary
  source (CSV files, matrix.def, char.def, unk.def, COPYING) is in
  [`mecab-ipadic/`](https://github.com/taku910/mecab/tree/5a7db65493a0b57d5fc31734e65300320aaf94c8/mecab-ipadic)
  at the 0.996 release commit.
- Package these files come from: Debian source package
  [mecab-ipadic](https://packages.debian.org/source/sid/mecab-ipadic), binary package
  mecab-ipadic-utf8, as shipped by Ubuntu
  ([launchpad.net/ubuntu/+source/mecab-ipadic](https://launchpad.net/ubuntu/+source/mecab-ipadic)).
- The analyser: MeCab 0.996 (same repository, commit 5a7db65), compiled to WebAssembly by the
  Globasa translator's build (`web/wasm/mecab/`) and used under MeCab's BSD licence option.
- `COPYING` in this repo is the upstream `mecab-ipadic/COPYING`, byte for byte. Its text is
  reproduced in full below, as the licence requires for every copy.

## Files

| File | Unpacked | Bytes | Gzipped | sha256 (unpacked) |
|---|---|---:|---:|---|
| `char.bin.gz` | char.bin | 262,496 | 644 | `81bba502ae48fa005a374819f15e44452eb68086a8b323ec20a044d514400832` |
| `dicrc.gz` | dicrc | 692 | 335 | `b58fe2cb8df8cb6f53f382476da104257d6ecbd2fce04eea0c67bec4337c7b2d` |
| `matrix.bin.gz` | matrix.bin | 3,463,716 | 1,674,835 | `ee44d7350cdcb680ebd699f83e121be1dc63310f8832d55bcb537a068177611a` |
| `sys.dic.gz` | sys.dic | 49,202,279 | 11,728,393 | `f1aeb72af5a31efd60b4a658098a7da14c66b4140b18f3d778755be29e5aceda` |
| `unk.dic.gz` | unk.dic | 5,690 | 777 | `a55cbb28acef6c8b51757e176b7c158540649b6b4d9e5849785b44596017f51f` |
| `mecab.json` | file list for the page | | | |
| `COPYING` | the licence (upstream mecab-ipadic/COPYING) | | | |

## Licence

```
Copyright 2000, 2001, 2002, 2003 Nara Institute of Science
and Technology.  All Rights Reserved.

Use, reproduction, and distribution of this software is permitted.
Any copy of this software, whether in its original form or modified,
must include both the above copyright notice and the following
paragraphs.

Nara Institute of Science and Technology (NAIST),
the copyright holders, disclaims all warranties with regard to this
software, including all implied warranties of merchantability and
fitness, in no event shall NAIST be liable for
any special, indirect or consequential damages or any damages
whatsoever resulting from loss of use, data or profits, whether in an
action of contract, negligence or other tortuous action, arising out
of or in connection with the use or performance of this software.

A large portion of the dictionary entries
originate from ICOT Free Software.  The following conditions for ICOT
Free Software applies to the current dictionary as well.

Each User may also freely distribute the Program, whether in its
original form or modified, to any third party or parties, PROVIDED
that the provisions of Section 3 ("NO WARRANTY") will ALWAYS appear
on, or be attached to, the Program, which is distributed substantially
in the same form as set out herein and that such intended
distribution, if actually made, will neither violate or otherwise
contravene any of the laws and regulations of the countries having
jurisdiction over the User or the intended distribution itself.

NO WARRANTY

The program was produced on an experimental basis in the course of the
research and development conducted during the project and is provided
to users as so produced on an experimental basis.  Accordingly, the
program is provided without any warranty whatsoever, whether express,
implied, statutory or otherwise.  The term "warranty" used herein
includes, but is not limited to, any warranty of the quality,
performance, merchantability and fitness for a particular purpose of
the program and the nonexistence of any infringement or violation of
any right of any third party.

Each user of the program will agree and understand, and be deemed to
have agreed and understood, that there is no warranty whatsoever for
the program and, accordingly, the entire risk arising from or
otherwise connected with the program is assumed by the user.

Therefore, neither ICOT, the copyright holder, or any other
organization that participated in or was otherwise related to the
development of the program and their respective officials, directors,
officers and other employees shall be held liable for any and all
damages, including, without limitation, general, special, incidental
and consequential damages, arising out of or otherwise in connection
with the use or inability to use the program or any product, material
or result produced or otherwise obtained by using the program,
regardless of whether they have been advised of, or otherwise had
knowledge of, the possibility of such damages at any time during the
project or thereafter.  Each user will be deemed to have agreed to the
foregoing by his or her commencement of use of the program.  The term
"use" as used herein includes, but is not limited to, the use,
modification, copying and distribution of the program and the
production of secondary products from the program.

In the case where the program, whether in its original form or
modified, was distributed or delivered to or received by a user from
any person, organization or entity other than ICOT, unless it makes or
grants independently of ICOT any specific warranty to the user in
writing, such person, organization or entity, will also be exempted
from and not be held liable to the user for any such damages as noted
above as far as the program is concerned.
```
