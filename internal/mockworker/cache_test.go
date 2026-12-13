package mockworker

import (
	"math/rand/v2"
	"strings"
	"testing"
)

// brute force twin
type refCache struct {
	blockChars int
	seen       map[string]bool
}

func (r *refCache) insert(prompt string) {
	for end := r.blockChars; end <= len(prompt); end += r.blockChars {
		r.seen[prompt[:end]] = true
	}
}

func (r *refCache) match(prompt string) int {
	n := 0
	for end := r.blockChars; end <= len(prompt) && r.seen[prompt[:end]]; end += r.blockChars {
		n++
	}
	return n
}

func TestPrefixCacheMatchesBruteForceWithoutEviction(t *testing.T) {
	const blockChars = 2
	rng := rand.New(rand.NewPCG(7, 7))
	c := newPrefixCache(1 << 20)
	ref := &refCache{blockChars: blockChars, seen: map[string]bool{}}
	for i := range 5000 {
		var b strings.Builder
		for range rng.IntN(12) {
			b.WriteByte("ab"[rng.IntN(2)])
		}
		prompt := b.String()
		hashes := blockHashes(prompt, blockChars)
		if got, want := c.match(hashes), ref.match(prompt); got != want {
			t.Fatalf("op %d prompt %q: match = %d, want %d", i, prompt, got, want)
		}
		if rng.IntN(2) == 0 {
			c.insert(hashes)
			ref.insert(prompt)
		}
	}
}

func TestBlockHashesCoverWholePrefix(t *testing.T) {
	a := blockHashes("xxyyzz", 2)
	b := blockHashes("qqyyzz", 2)
	if len(a) != 3 || len(b) != 3 {
		t.Fatalf("got %d and %d hashes, want 3 each", len(a), len(b))
	}
	for i := range a {
		if a[i] == b[i] {
			t.Fatalf("block %d hashes equal although block 0 differs", i)
		}
	}
	if got := blockHashes("xxyyz", 2); len(got) != 2 {
		t.Fatalf("partial block was hashed: %d hashes", len(got))
	}
}

func TestPrefixCacheEvictsChainTailsFirst(t *testing.T) {
	c := newPrefixCache(3)
	long := blockHashes("aabbcc", 2)
	c.insert(long)
	c.insert(blockHashes("zz", 2))
	if c.len() != 3 {
		t.Fatalf("len = %d, want 3", c.len())
	}
	if got := c.match(long); got != 2 {
		t.Fatalf("match after eviction = %d, want 2 (only the last block dropped)", got)
	}
}

func TestPrefixCacheStaysBounded(t *testing.T) {
	c := newPrefixCache(10)
	rng := rand.New(rand.NewPCG(3, 3))
	for range 1000 {
		b := make([]byte, 2*(1+rng.IntN(8)))
		for i := range b {
			b[i] = byte('a' + rng.IntN(4))
		}
		c.insert(blockHashes(string(b), 2))
		if c.len() > 10 {
			t.Fatalf("len = %d, cap is 10", c.len())
		}
		if len(c.items) != c.len() {
			t.Fatalf("map holds %d, list holds %d", len(c.items), c.len())
		}
	}
}

func TestPrefixCacheOffRemembersNothing(t *testing.T) {
	c := newPrefixCache(0)
	h := blockHashes("aabb", 2)
	c.insert(h)
	if got := c.match(h); got != 0 {
		t.Fatalf("match = %d with the cache off", got)
	}
}
