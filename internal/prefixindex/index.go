package prefixindex

import (
	"container/list"
	"errors"
	"sync"
	"time"
)

// one worker's prefix predictions compared with cached_tokens
type Counts struct {
	TP int
	FP int
	FN int
}

func (c Counts) Precision() float64 {
	d := c.TP + c.FP
	if d == 0 {
		return 0
	}
	return float64(c.TP) / float64(d)
}

func (c Counts) Recall() float64 {
	d := c.TP + c.FN
	if d == 0 {
		return 0
	}
	return float64(c.TP) / float64(d)
}

// maps a prompt's hash chain to the workers that were sent it
type Index struct {
	mu     sync.Mutex
	chunk  int
	max    int
	ttl    time.Duration
	root   *node
	nodes  int
	lru    *list.List
	counts map[string]Counts
}

type node struct {
	hash     uint64
	parent   *node
	children map[uint64]*node
	seen     map[string]time.Time
	elem     *list.Element
}

func New(chunkChars, maxNodes int, ttl time.Duration) (*Index, error) {
	if chunkChars < 1 || maxNodes < 1 || ttl <= 0 {
		return nil, errors.New("prefix index: chunk size, max nodes, and ttl must be > 0")
	}
	x := &Index{
		chunk:  chunkChars,
		max:    maxNodes,
		ttl:    ttl,
		lru:    list.New(),
		counts: make(map[string]Counts),
	}
	x.root = &node{children: map[uint64]*node{}, seen: map[string]time.Time{}}
	x.root.elem = x.lru.PushFront(x.root)
	x.nodes = 1
	return x, nil
}

// returns how many leading chunks of text each worker was sent and that are still inside the TTL
func (x *Index) Lookup(text string, now time.Time) map[string]int {
	hits := make(map[string]int)
	x.mu.Lock()
	defer x.mu.Unlock()
	n := x.root
	x.touch(n)
	for i, h := range hashChain(text, x.chunk) {
		child := n.children[h]
		if child == nil {
			break
		}
		x.prune(child, now)
		if len(child.seen) == 0 && len(child.children) == 0 {
			x.unlink(child)
			break
		}
		x.touch(child)
		for w := range child.seen {
			hits[w] = i + 1
		}
		n = child
	}
	return hits
}

// records that worker was sent text
func (x *Index) Note(worker, text string, now time.Time) {
	if worker == "" {
		return
	}
	chain := hashChain(text, x.chunk)
	if len(chain) == 0 {
		return
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	n := x.root
	x.touch(n)
	for _, h := range chain {
		child := n.children[h]
		if child == nil {
			if x.nodes >= x.max && !x.evictOne(n) {
				return
			}
			child = &node{
				hash:     h,
				parent:   n,
				children: map[uint64]*node{},
				seen:     map[string]time.Time{},
			}
			n.children[h] = child
			child.elem = x.lru.PushFront(child)
			x.nodes++
		}
		child.seen[worker] = now
		x.touch(child)
		n = child
	}
}

// removes every stamp for worker
func (x *Index) Drop(worker string) {
	x.mu.Lock()
	defer x.mu.Unlock()
	x.drop(x.root, worker)
	x.sweep(x.root)
}

// updates precision counters from one finished request
func (x *Index) Feedback(worker string, predictedChunks, cachedTokens int) {
	if cachedTokens < 0 {
		cachedTokens = 0
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	c := x.counts[worker]
	switch {
	case predictedChunks > 0 && cachedTokens > 0:
		c.TP++
	case predictedChunks > 0:
		c.FP++
	case cachedTokens > 0:
		c.FN++
	}
	x.counts[worker] = c
}

func (x *Index) Precision(worker string) Counts {
	x.mu.Lock()
	defer x.mu.Unlock()
	return x.counts[worker]
}

func (x *Index) Nodes() int {
	x.mu.Lock()
	defer x.mu.Unlock()
	return x.nodes
}

func (x *Index) touch(n *node) {
	if n != nil && n.elem != nil {
		x.lru.MoveToFront(n.elem)
	}
}

func (x *Index) prune(n *node, now time.Time) {
	for w, at := range n.seen {
		if now.Sub(at) > x.ttl {
			delete(n.seen, w)
		}
	}
}

func (x *Index) evictOne(protect *node) bool {
	for e := x.lru.Back(); e != nil; e = e.Prev() {
		n := e.Value.(*node)
		if n == x.root || n == protect || len(n.children) > 0 {
			continue
		}
		x.unlink(n)
		return true
	}
	return false
}

func (x *Index) unlink(n *node) {
	if n == nil || n == x.root {
		return
	}
	if n.parent != nil {
		delete(n.parent.children, n.hash)
	}
	if n.elem != nil {
		x.lru.Remove(n.elem)
	}
	x.nodes--
}

func (x *Index) drop(n *node, worker string) {
	delete(n.seen, worker)
	for _, c := range n.children {
		x.drop(c, worker)
	}
}

func (x *Index) sweep(n *node) {
	for h, c := range n.children {
		x.sweep(c)
		if len(c.children) == 0 && len(c.seen) == 0 {
			delete(n.children, h)
			if c.elem != nil {
				x.lru.Remove(c.elem)
			}
			x.nodes--
		}
	}
}
