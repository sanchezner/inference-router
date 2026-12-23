package prefixindex

import (
	"math/rand/v2"
	"strings"
	"testing"
	"time"
)

func TestNormalizeChatJoinsRoleAndContent(t *testing.T) {
	got := NormalizeChat([]Message{
		{Role: "system", Content: "be brief"},
		{Role: "user", Content: "hi"},
	})
	want := "system\nbe brief\nuser\nhi\n"
	if got != want {
		t.Fatalf("chat text = %q", got)
	}
	if NormalizeCompletion("as-is") != "as-is" {
		t.Fatal("completion text was rewritten")
	}
}

func TestIndexMatchesBruteForce(t *testing.T) {
	const chunk = 4
	x := mustIndex(t, chunk, 10000, time.Hour)
	naive := map[string]map[string]time.Time{}
	rng := rand.New(rand.NewPCG(11, 12))
	now := time.Unix(1_700_000_000, 0)
	workers := []string{"a", "b", "c", "d"}
	var prompts []string
	for step := range 80 {
		if len(prompts) == 0 || rng.IntN(2) == 0 {
			text := randomText(rng, rng.IntN(24))
			w := workers[rng.IntN(len(workers))]
			at := now.Add(time.Duration(step) * time.Second)
			x.Note(w, text, at)
			noteNaive(naive, text, w, at)
			prompts = append(prompts, text)
			continue
		}
		text := prompts[rng.IntN(len(prompts))]
		if rng.IntN(3) == 0 {
			text += randomText(rng, rng.IntN(8))
		}
		at := now.Add(time.Duration(step) * time.Second)
		if !sameHits(x.Lookup(text, at), naiveLookup(naive, text, chunk, at, time.Hour)) {
			t.Fatalf("step %d text %q\nindex %v\nnaive %v", step, text, x.Lookup(text, at), naiveLookup(naive, text, chunk, at, time.Hour))
		}
	}
}

func TestTTLDropsExpiredStamps(t *testing.T) {
	x := mustIndex(t, 4, 100, time.Second)
	start := time.Unix(1_700_000_000, 0)
	x.Note("a", "abcdefgh", start)
	if got := x.Lookup("abcdefgh", start.Add(time.Second)); got["a"] != 2 {
		t.Fatalf("inside ttl: %v", got)
	}
	if got := x.Lookup("abcdefgh", start.Add(time.Second+time.Nanosecond)); len(got) != 0 {
		t.Fatalf("after ttl: %v", got)
	}
}

func TestEvictionBoundsNodesAndDropsForgottenWorkers(t *testing.T) {
	x := mustIndex(t, 2, 3, time.Hour)
	now := time.Unix(1_700_000_000, 0)
	long := strings.Repeat("z", 20)
	x.Note("long", long, now)
	if x.Nodes() != 3 {
		t.Fatalf("nodes = %d, want the cap", x.Nodes())
	}
	if got := x.Lookup(long, now)["long"]; got != 2 {
		t.Fatalf("capped chain = %d, want 2 chunks under the root", got)
	}

	x.Note("a", "aa", now)
	x.Note("b", "bb", now)
	x.Note("c", "cc", now.Add(time.Second))
	if x.Nodes() > 3 {
		t.Fatalf("nodes = %d, cap 3", x.Nodes())
	}
	if _, ok := x.Lookup("aa", now.Add(time.Second))["a"]; ok {
		t.Fatal("evicted worker a still matched")
	}
	x.Drop("c")
	if _, ok := x.Lookup("cc", now.Add(time.Second))["c"]; ok {
		t.Fatal("dropped worker c still matched")
	}
}

func TestFeedbackCountsOverlap(t *testing.T) {
	x := mustIndex(t, 4, 10, time.Hour)
	x.Feedback("a", 2, 10)
	x.Feedback("a", 2, 0)
	x.Feedback("a", 0, 4)
	x.Feedback("a", 0, 0)
	c := x.Precision("a")
	if c.TP != 1 || c.FP != 1 || c.FN != 1 {
		t.Fatalf("counts = %+v", c)
	}
	if c.Precision() != 0.5 || c.Recall() != 0.5 {
		t.Fatalf("precision %v recall %v", c.Precision(), c.Recall())
	}
}

func TestSharedPrefixFindsTheEarlierWorker(t *testing.T) {
	x := mustIndex(t, 4, 100, time.Hour)
	now := time.Unix(1_700_000_000, 0)
	x.Note("a", "abcdefghIIII", now)
	x.Note("b", "abcdefghJJJJ", now)
	hits := x.Lookup("abcdefghKKKK", now)
	if hits["a"] != 2 || hits["b"] != 2 {
		t.Fatalf("hits = %v", hits)
	}
	if x.Lookup("zzzzefghIIII", now)["a"] != 0 {
		t.Fatal("unrelated prompt matched")
	}
}

func TestGrownPromptMatchesAStoredPartialChunk(t *testing.T) {
	x := mustIndex(t, 8, 100, time.Hour)
	now := time.Unix(1_700_000_000, 0)
	x.Note("a", "abcd", now)
	if got := x.Lookup("abcdefgh", now)["a"]; got != 1 {
		t.Fatalf("grown prompt match = %d, want 1", got)
	}
	if got := x.Lookup("ab", now)["a"]; got != 1 {
		t.Fatalf("shorter prompt match = %d, want 1", got)
	}
	if x.Lookup("abzz", now)["a"] != 0 {
		t.Fatal("diverging prompt matched")
	}
}

func TestShorterQueryMatchesALongerStoredChunk(t *testing.T) {
	x := mustIndex(t, 8, 100, time.Hour)
	now := time.Unix(1_700_000_000, 0)
	x.Note("a", "abcdefgh", now)
	if got := x.Lookup("abcd", now)["a"]; got != 1 {
		t.Fatalf("prefix query match = %d, want 1", got)
	}
}

func mustIndex(t *testing.T, chunk, nodes int, ttl time.Duration) *Index {
	t.Helper()
	x, err := New(chunk, nodes, ttl)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func randomText(rng *rand.Rand, n int) string {
	const letters = "abcdefghijklmnopqrstuvwxyz"
	b := make([]byte, n)
	for i := range b {
		b[i] = letters[rng.IntN(len(letters))]
	}
	return string(b)
}

func noteNaive(m map[string]map[string]time.Time, text, worker string, at time.Time) {
	if m[text] == nil {
		m[text] = map[string]time.Time{}
	}
	m[text][worker] = at
}

func naiveLookup(m map[string]map[string]time.Time, text string, chunk int, now time.Time, ttl time.Duration) map[string]int {
	hits := map[string]int{}
	for stored, workers := range m {
		share := chunkShare(stored, text, chunk)
		if share == 0 {
			continue
		}
		for w, at := range workers {
			if now.Sub(at) > ttl {
				continue
			}
			if share > hits[w] {
				hits[w] = share
			}
		}
	}
	return hits
}

func chunkShare(stored, query string, chunk int) int {
	s := []byte(stored)
	q := []byte(query)
	i := 0
	n := 0
	for i < len(s) && i < len(q) {
		sp := s[i:min(i+chunk, len(s))]
		qp := q[i:min(i+chunk, len(q))]
		if !(hasPrefix(qp, sp) || hasPrefix(sp, qp)) {
			break
		}
		n++
		if len(sp) < chunk || len(qp) < chunk {
			break
		}
		i += chunk
	}
	return n
}

func hasPrefix(b, prefix []byte) bool {
	if len(prefix) > len(b) {
		return false
	}
	for i := range prefix {
		if b[i] != prefix[i] {
			return false
		}
	}
	return true
}

func TestTotalsSumWorkerCounts(t *testing.T) {
	x := mustIndex(t, 4, 100, time.Hour)
	x.Feedback("a", 1, 4)
	x.Feedback("b", 1, 0)
	x.Feedback("a", 0, 2)
	got := x.Totals()
	if got.TP != 1 || got.FP != 1 || got.FN != 1 {
		t.Fatalf("totals = %+v", got)
	}
}

func sameHits(a, b map[string]int) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	return true
}
