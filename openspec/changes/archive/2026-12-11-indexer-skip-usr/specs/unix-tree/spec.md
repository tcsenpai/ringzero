## ADDED Requirements

### Requirement: File indexer skips system trees
The file indexer SHALL walk only the user's files: it SHALL not walk /tmp, /lib, /usr (headers, libraries, sources, licenses), /var/lib/ringzero or the virtual /proc, /sys, /dev and /etc trees.
Source: kernel/src/fs.rs indexed

#### Scenario: License texts stay out of memory
- **WHEN** /usr/share/licenses/sqlite/LICENSE exists and the user asks the agent to search the files for "share freely"
- **THEN** no hit names a path under /usr

