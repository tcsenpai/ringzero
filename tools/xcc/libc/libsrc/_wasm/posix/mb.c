// ringzero (T194): UTF-8 is the one multibyte encoding (ringzero's C locale is C.UTF-8)
#include <errno.h>
#include <stdlib.h>
#include <wchar.h>

int mbsinit(const mbstate_t *ps) { return ps == NULL || ps->__opaque1 == 0; }

// shortcut: a character split across calls (n too small) is reported as incomplete (-2) without keeping its
// first bytes in the state; callers here always pass the whole string
size_t mbrtowc(wchar_t *restrict pwc, const char *restrict s, size_t n, mbstate_t *restrict ps) {
  (void)ps;
  if (s == NULL)
    return 0;
  if (n == 0)
    return (size_t)-2;
  const unsigned char *p = (const unsigned char *)s;
  unsigned c = p[0], len, min;
  if (c < 0x80) { len = 1; min = 0; }
  else if (c >= 0xc2 && c < 0xe0) { len = 2; c &= 0x1f; min = 0x80; }
  else if (c >= 0xe0 && c < 0xf0) { len = 3; c &= 0x0f; min = 0x800; }
  else if (c >= 0xf0 && c < 0xf5) { len = 4; c &= 0x07; min = 0x10000; }
  else { errno = EILSEQ; return (size_t)-1; }
  for (unsigned i = 1; i < len; ++i) {
    if (i >= n)
      return (size_t)-2;
    if ((p[i] & 0xc0) != 0x80) {
      errno = EILSEQ;
      return (size_t)-1;
    }
    c = c << 6 | (p[i] & 0x3f);
  }
  if (c < min || c > 0x10ffff || (c >= 0xd800 && c < 0xe000)) {
    errno = EILSEQ;
    return (size_t)-1;
  }
  if (pwc != NULL)
    *pwc = c;
  return c == 0 ? 0 : len;
}

size_t mbrlen(const char *restrict s, size_t n, mbstate_t *restrict ps) { return mbrtowc(NULL, s, n, ps); }

int mbtowc(wchar_t *restrict pwc, const char *restrict s, size_t n) {
  if (s == NULL)
    return 0;  // stateless
  size_t r = mbrtowc(pwc, s, n, NULL);
  return r == (size_t)-2 ? (errno = EILSEQ, -1) : (int)r;
}

int mblen(const char *s, size_t n) { return mbtowc(NULL, s, n); }

size_t wcrtomb(char *restrict s, wchar_t wc, mbstate_t *restrict ps) {
  (void)ps;
  char buf[4];
  if (s == NULL)
    s = buf, wc = 0;
  unsigned c = wc;
  if (c < 0x80) { s[0] = c; return 1; }
  if (c < 0x800) { s[0] = 0xc0 | c >> 6; s[1] = 0x80 | (c & 0x3f); return 2; }
  if (c >= 0xd800 && c < 0xe000) { errno = EILSEQ; return (size_t)-1; }
  if (c < 0x10000) { s[0] = 0xe0 | c >> 12; s[1] = 0x80 | (c >> 6 & 0x3f); s[2] = 0x80 | (c & 0x3f); return 3; }
  if (c < 0x110000) {
    s[0] = 0xf0 | c >> 18; s[1] = 0x80 | (c >> 12 & 0x3f); s[2] = 0x80 | (c >> 6 & 0x3f); s[3] = 0x80 | (c & 0x3f);
    return 4;
  }
  errno = EILSEQ;
  return (size_t)-1;
}

int wctomb(char *s, wchar_t wc) { return s == NULL ? 0 : (int)wcrtomb(s, wc, NULL); }

size_t mbstowcs(wchar_t *restrict ws, const char *restrict s, size_t n) {
  size_t i = 0;
  for (; ws == NULL || i < n; ++i) {
    wchar_t c;
    size_t r = mbrtowc(&c, s, 4, NULL);
    if (r == (size_t)-1 || r == (size_t)-2)
      return (size_t)-1;
    if (ws != NULL)
      ws[i] = c;
    if (r == 0)
      return i;
    s += r;
  }
  return i;
}

size_t wcstombs(char *restrict s, const wchar_t *restrict ws, size_t n) {
  size_t o = 0;
  for (;; ++ws) {
    char buf[4];
    size_t r = wcrtomb(buf, *ws, NULL);
    if (r == (size_t)-1)
      return (size_t)-1;
    if (*ws == 0) {
      if (s != NULL && o < n)
        s[o] = '\0';
      return o;
    }
    if (s != NULL) {
      if (o + r > n)
        return o;
      for (size_t i = 0; i < r; ++i)
        s[o + i] = buf[i];
    }
    o += r;
  }
}

size_t wcslen(const wchar_t *s) {
  size_t n = 0;
  while (s[n])
    ++n;
  return n;
}
