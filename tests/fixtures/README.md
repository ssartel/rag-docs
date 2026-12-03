# Test fixtures for stage 1 (loading and chunking)

Small, fictional files for unit tests. They are data, not code: tests read them, never modify them.
The real sample documents live in `test_data/sample_docs/`.

Use a small `chunk_size` in tests (for example 300 characters) so that the long inputs below
actually get split. With the default size most of them would fit into one chunk.

| File | What it is for | What to check |
| --- | --- | --- |
| `nested-headings.md` | Heading paths | `Office Guide > Kitchen > Coffee machine > Cleaning schedule`; after `## Parking ##` the deeper levels are reset and the closing `##` is not part of the title; `#hashtag-without-space` is plain text; a second `#` heading resets everything; a jump from level 1 to level 3 does not crash |
| `code-block.md` | `#` inside fenced code | Lines starting with `#` or `##` inside the backtick and the tilde fences are not headings; `Rollback` is the next section after the code |
| `no-headings.md` | Markdown without headings | Chunks are produced; the heading path is empty, or derived from the file name if you decide so (document the decision) |
| `plain.txt` | `.txt` loader, long paragraph | One paragraph of about 1,100 characters is split by sentences; no sentence is lost; no chunk exceeds `chunk_size` |
| `long-sentence.txt` | One sentence longer than `chunk_size` | About 1,500 characters without a period inside: split by words, no chunk exceeds `chunk_size`, no word is lost or cut in half |
| `multi-page.pdf` | `.pdf` loader, page numbers | Pages 1 to 3 have text, page 4 is blank. Every chunk has the right page number; the blank page produces no chunks |
| `empty.md` | Empty file | No chunks and no crash, or a clear error: decide which and test it |
| `whitespace-only.txt` | Only spaces and newlines | Same behaviour as an empty file |
| `table.csv` | Unsupported file type | A clear error that names the file type |

## Windows line endings (CRLF)

There is no CRLF fixture on purpose: git can convert line endings on checkout (`core.autocrlf`),
so a committed CRLF file may silently become LF. Build the CRLF input inside the test instead,
for example by writing `nested-headings.md` with `\n` replaced by `\r\n` into pytest's `tmp_path`.
Check that headings are still detected and that no `\r` ends up in chunk text or heading titles.

For the same reason `.gitattributes` marks `*.pdf` as binary: the fixture PDF is plain ASCII, and
without this git could treat it as text and change its line endings, which breaks the byte offsets
inside the file.

## Things to notice in `multi-page.pdf`

Text extracted from a PDF does not look like the source document:

- Lines are hard-wrapped in the middle of sentences, and there are no blank lines between
  paragraphs. Splitting PDF text "by paragraphs" on blank lines will not work as it does for Markdown.
- The last sentence on page 2 continues on page 3 ("... within" / "two weeks."). Decide which page a
  chunk gets when its text spans two pages, and write it down: this is a design decision, not a bug.
- The PDF has no Markdown headings, so its chunks have an empty heading path.

The PDF is ASCII-only and uncompressed on purpose, so it can be inspected in a text editor.
