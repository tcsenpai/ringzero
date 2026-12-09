## ADDED Requirements

### Requirement: C compiler's libc
The libc that cc.wasm is built with and links into programs (XCC's, with tools/xcc/libc.patch) SHALL allocate in O(1) with size classes, buffer writes to regular files fully, and give a character pushed back by ungetc to the next read of any kind.
Source: tools/xcc/libc.patch; tools/xcc.sh

#### Scenario: ungetc then fread
- **WHEN** a program built by cc reads a character with fgetc, pushes it back with ungetc and calls fread for 3 bytes
- **THEN** fread returns 3 and its first byte is the pushed-back character

#### Scenario: hex float without digits
- **WHEN** Lua built by cc runs `print(tonumber("0x 2"))`
- **THEN** it prints `nil`
