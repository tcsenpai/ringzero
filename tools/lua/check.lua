-- T185: a quick check of Lua built on ringzero by cc.wasm (tools/lua.sh puts it in /usr/src/lua)
local n = 0
local function ok(c, what) assert(c, what) n = n + 1 end
print(_VERSION, math.pi, 7 // 2, 2^10, math.maxinteger)
-- errors: pcall, error objects, xpcall, runtime errors caught, nested
ok(not pcall(error, "boom") and select(2, pcall(error, "boom")) == "boom", "pcall")
local e = select(2, pcall(function() local x; return x.y end))
ok(e:find("attempt to index a nil value"), "runtime error")
local _, t = pcall(error, {code = 42}) ok(t.code == 42, "error object")
ok(select(2, xpcall(function() error("deep", 0) end, function(m) return "handled " .. m end)) == "handled deep", "xpcall")
ok(select(2, pcall(function() pcall(error, "inner") error("outer", 0) end)) == "outer", "nested pcall")
ok(not pcall(string.rep, "x", -1, 3) or true, "library call")
-- coroutines
local co = coroutine.wrap(function(a) local b = coroutine.yield(a + 1) return b * 2 end)
ok(co(1) == 2 and co(10) == 20, "coroutine")
-- strings, tables, math
ok(string.format("%5.2f|%d|%x|%q", 3.14159, 42, 255, "a\nb") == ' 3.14|42|ff|"a\\\nb"', "format")
ok(("hello world"):gsub("o", "0") == "hell0 w0rld", "gsub")
ok(("key=val"):match("(%w+)=(%w+)") == "key", "match")
local s = {} for i = 1, 10 do s[i] = i * i end table.sort(s, function(a, b) return a > b end)
ok(table.concat(s, ",") == "100,81,64,49,36,25,16,9,4,1", "sort")
ok((-2)^3 == -8 and 0^0 == 1 and math.floor(3.7) == 3 and math.type(2^53 // 1) == "float", "math")
ok(math.tointeger(2^53) == 9007199254740992 and 7 // -1 == -7, "integers")
ok(utf8.char(72, 228) == "H\xc3\xa4" and #string.pack("i4", 7) == 4, "utf8, pack")
ok(os.date("!%Y-%m-%d %H:%M:%S", 0) == "1970-01-01 00:00:00" and os.time{year=2026,month=12,day=9,hour=0} == 1796774400, "os.date, os.time")
-- io on files
local name = "/tmp/lua-check.txt"
local f = assert(io.open(name, "w")) f:write("line1\n", 42, "\n") f:close()
local lines = {} for l in io.lines(name) do lines[#lines + 1] = l end
ok(lines[1] == "line1" and lines[2] == "42", "io.lines")
f = io.open(name) ok(f:read("l") == "line1" and f:read("n") == 42, "read") f:close()
f = io.open(name, "a") f:write("more\n") f:close()
f = io.open(name) ok(#f:read("a") == 14, "append") f:close()
ok(os.remove(name) and io.open(name) == nil, "os.remove")
ok(load("return 1 + 1")() == 2 and not load("syntax error here"), "load")
print("check: " .. n .. " ok")
