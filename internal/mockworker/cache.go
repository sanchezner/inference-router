package mockworker

import (
	"container/list"
	"encoding/binary"
	"hash/fnv"
)

func blockHashes(prompt string, blockChars int) []uint64 {
	n := len(prompt) / blockChars
	out := make([]uint64, n)
	var prev [8]byte
	for i := range n {
		h := fnv.New64a()
		h.Write(prev[:])
		h.Write([]byte(prompt[i*blockChars : (i+1)*blockChars]))
		out[i] = h.Sum64()
		binary.LittleEndian.PutUint64(prev[:], out[i])
	}
	return out
}

type prefixCache struct {
	cap   int
	order *list.List // front is most recent
	items map[uint64]*list.Element
}

func newPrefixCache(capBlocks int) *prefixCache {
	return &prefixCache{cap: capBlocks, order: list.New(), items: make(map[uint64]*list.Element)}
}

func (c *prefixCache) match(hashes []uint64) int {
	n := 0
	for n < len(hashes) {
		if _, ok := c.items[hashes[n]]; !ok {
			break
		}
		n++
	}
	c.touch(hashes[:n])
	return n
}

func (c *prefixCache) insert(hashes []uint64) {
	if c.cap == 0 {
		return
	}
	for _, h := range hashes {
		if _, ok := c.items[h]; !ok {
			c.items[h] = c.order.PushFront(h)
		}
	}
	c.touch(hashes)
	for c.order.Len() > c.cap {
		last := c.order.Back()
		c.order.Remove(last)
		delete(c.items, last.Value.(uint64))
	}
}

func (c *prefixCache) touch(hashes []uint64) {
	for i := len(hashes) - 1; i >= 0; i-- {
		c.order.MoveToFront(c.items[hashes[i]])
	}
}

func (c *prefixCache) len() int { return c.order.Len() }
