package prefixindex

import (
	"encoding/binary"
	"hash/fnv"
	"strings"
)

// a chat turn
type Message struct {
	Role    string
	Content string
}

// returns completion prompt unchanged
func NormalizeCompletion(prompt string) string { return prompt }

// joins messages as role, newline, content, newline
func NormalizeChat(messages []Message) string {
	var b strings.Builder
	for _, m := range messages {
		b.WriteString(m.Role)
		b.WriteByte('\n')
		b.WriteString(m.Content)
		b.WriteByte('\n')
	}
	return b.String()
}

// hashes the first n bytes of text
func HashPrefix(text string, n int) uint64 {
	b := []byte(text)
	if n < len(b) {
		b = b[:n]
	}
	h := fnv.New64a()
	_, _ = h.Write(b)
	return h.Sum64()
}

// splits text into chunks of at most chunk bytes and hashes each chunk with the previous hash, so chunk i covers bytes 0..i
func hashChain(text string, chunk int) []uint64 {
	b := []byte(text)
	if chunk < 1 || len(b) == 0 {
		return nil
	}
	out := make([]uint64, 0, (len(b)+chunk-1)/chunk)
	var prev uint64
	for len(b) > 0 {
		n := chunk
		if n > len(b) {
			n = len(b)
		}
		h := fnv.New64a()
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], prev)
		_, _ = h.Write(buf[:])
		_, _ = h.Write(b[:n])
		prev = h.Sum64()
		out = append(out, prev)
		b = b[n:]
	}
	return out
}

// byte slices hashChain covers
func chunks(text string, chunk int) []string {
	b := []byte(text)
	if chunk < 1 || len(b) == 0 {
		return nil
	}
	out := make([]string, 0, (len(b)+chunk-1)/chunk)
	for len(b) > 0 {
		n := chunk
		if n > len(b) {
			n = len(b)
		}
		out = append(out, string(b[:n]))
		b = b[n:]
	}
	return out
}
