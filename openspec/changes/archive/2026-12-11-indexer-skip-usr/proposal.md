## Why
T197 shipped license texts for the /bin apps in /usr/share/licenses. The file indexer walked /usr, so license
texts, C headers and sbase sources reached the agent as the user's documents: a file search for an unrelated word
returned the sbase and lua licenses first, and /usr/include/stdlib.h showed up in the [memory] slot.

## What Changes
- `fs::indexed` skips /usr, next to /tmp, /lib and /var/lib/ringzero.

## Impact
- kernel/src/fs.rs. Specs: unix-tree (new requirement). Docs: INFO.md.
