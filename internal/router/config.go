package router

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"strings"
	"time"
)

const PolicyRoundRobin = "roundrobin"

const (
	StateHealthy  = "healthy"
	StateSuspect  = "suspect"
	StateEjected  = "ejected"
	StateDraining = "draining"
)

const defaultShutdown = 5 * time.Second

type Config struct {
	Workers       []Worker
	Timeouts      Timeouts
	Health        Health
	Policy        string
	MaxRetries    int
	Shutdown      time.Duration
	StatsInterval time.Duration
	Load          LoadWeights
	MaxInflight   int
	Prefix        Prefix

	MaxInflightPerWorker int           // 0 = no cap
	QueueBudget          time.Duration // 0 = never shed on estimated wait
}

type Prefix struct {
	ChunkChars    int
	MinMatch      int
	AffinitySlack float64
	MaxNodes      int
	TTL           time.Duration
	HashChars     int
}

// singular engine proc that may get work from the router
type Worker struct {
	ID  string
	URL string
}

type Timeouts struct {
	Connect         time.Duration
	TimeToFirstByte time.Duration
	Idle            time.Duration
}

// probe and ejection policy
type Health struct {
	Interval             time.Duration
	FailuresToEject      int
	SuccessesToReinstate int
	Backoff              time.Duration
}

type fileConfig struct {
	Workers     []fileWorker `json:"workers"`
	Timeouts    fileTimeouts `json:"timeouts"`
	Health      fileHealth   `json:"health"`
	Policy      string       `json:"policy"`
	MaxRetries  *int         `json:"max_retries"`
	Shutdown    string       `json:"shutdown"`
	Stats       *fileStats   `json:"stats"`
	Load        *fileLoad    `json:"load"`
	MaxInflight *int         `json:"max_inflight"`
	Prefix      *filePrefix  `json:"prefix"`

	MaxInflightPerWorker *int   `json:"max_inflight_per_worker"`
	QueueBudget          string `json:"queue_budget"`
}

type filePrefix struct {
	ChunkChars    *int     `json:"chunk_chars"`
	MinMatch      *int     `json:"min_match"`
	AffinitySlack *float64 `json:"affinity_slack"`
	MaxNodes      *int     `json:"max_nodes"`
	TTL           string   `json:"ttl"`
	HashChars     *int     `json:"hash_chars"`
}

type fileStats struct {
	Interval string `json:"interval"`
}

type fileLoad struct {
	Queue    *float64 `json:"queue"`
	Prefill  *float64 `json:"prefill"`
	Pressure *float64 `json:"pressure"`
}

type fileWorker struct {
	ID  string `json:"id"`
	URL string `json:"url"`
}

type fileTimeouts struct {
	Connect         string `json:"connect"`
	TimeToFirstByte string `json:"time_to_first_byte"`
	Idle            string `json:"idle"`
}

type fileHealth struct {
	Interval             string `json:"interval"`
	FailuresToEject      int    `json:"failures_to_eject"`
	SuccessesToReinstate int    `json:"successes_to_reinstate"`
	Backoff              string `json:"backoff"`
}

func Load(path string) (Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("read config: %w", err)
	}
	cfg, err := Parse(b)
	if err != nil {
		return Config{}, fmt.Errorf("%s: %w", path, err)
	}
	return cfg, nil
}

func Parse(b []byte) (Config, error) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	var raw fileConfig
	if err := dec.Decode(&raw); err != nil {
		return Config{}, err
	}
	if dec.More() {
		return Config{}, errors.New("must be one JSON object")
	}
	cfg := Config{
		Workers: make([]Worker, len(raw.Workers)),
		Policy:  raw.Policy,
	}
	for i, w := range raw.Workers {
		cfg.Workers[i] = Worker{ID: w.ID, URL: w.URL}
	}
	var err error
	if cfg.Timeouts.Connect, err = parseTimeout("timeouts.connect", raw.Timeouts.Connect); err != nil {
		return Config{}, err
	}
	if cfg.Timeouts.TimeToFirstByte, err = parseTimeout("timeouts.time_to_first_byte", raw.Timeouts.TimeToFirstByte); err != nil {
		return Config{}, err
	}
	if cfg.Timeouts.Idle, err = parseTimeout("timeouts.idle", raw.Timeouts.Idle); err != nil {
		return Config{}, err
	}
	if cfg.Health.Interval, err = parseTimeout("health.interval", raw.Health.Interval); err != nil {
		return Config{}, err
	}
	if cfg.Health.Backoff, err = parseTimeout("health.backoff", raw.Health.Backoff); err != nil {
		return Config{}, err
	}
	cfg.Health.FailuresToEject = raw.Health.FailuresToEject
	cfg.Health.SuccessesToReinstate = raw.Health.SuccessesToReinstate
	cfg.MaxRetries = 1
	if raw.MaxRetries != nil {
		cfg.MaxRetries = *raw.MaxRetries
	}
	cfg.Shutdown = defaultShutdown
	if raw.Shutdown != "" {
		if cfg.Shutdown, err = parseTimeout("shutdown", raw.Shutdown); err != nil {
			return Config{}, err
		}
	}
	cfg.StatsInterval = cfg.Health.Interval
	if raw.Stats != nil {
		if cfg.StatsInterval, err = parseTimeout("stats.interval", raw.Stats.Interval); err != nil {
			return Config{}, err
		}
	}
	cfg.Load = defaultLoadWeights()
	if raw.Load != nil {
		if raw.Load.Queue != nil {
			cfg.Load.Queue = *raw.Load.Queue
		}
		if raw.Load.Prefill != nil {
			cfg.Load.Prefill = *raw.Load.Prefill
		}
		if raw.Load.Pressure != nil {
			cfg.Load.Pressure = *raw.Load.Pressure
		}
	}
	if raw.MaxInflight != nil {
		cfg.MaxInflight = *raw.MaxInflight
	}
	if raw.MaxInflightPerWorker != nil {
		cfg.MaxInflightPerWorker = *raw.MaxInflightPerWorker
	}
	if raw.QueueBudget != "" {
		if cfg.QueueBudget, err = parseTimeout("queue_budget", raw.QueueBudget); err != nil {
			return Config{}, err
		}
	}
	cfg.Prefix = defaultPrefix()
	if raw.Prefix != nil {
		if raw.Prefix.ChunkChars != nil {
			cfg.Prefix.ChunkChars = *raw.Prefix.ChunkChars
		}
		if raw.Prefix.MinMatch != nil {
			cfg.Prefix.MinMatch = *raw.Prefix.MinMatch
		}
		if raw.Prefix.AffinitySlack != nil {
			cfg.Prefix.AffinitySlack = *raw.Prefix.AffinitySlack
		}
		if raw.Prefix.MaxNodes != nil {
			cfg.Prefix.MaxNodes = *raw.Prefix.MaxNodes
		}
		if raw.Prefix.TTL != "" {
			if cfg.Prefix.TTL, err = parseTimeout("prefix.ttl", raw.Prefix.TTL); err != nil {
				return Config{}, err
			}
		}
		if raw.Prefix.HashChars != nil {
			cfg.Prefix.HashChars = *raw.Prefix.HashChars
		}
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func parseTimeout(name, raw string) (time.Duration, error) {
	if raw == "" {
		return 0, fmt.Errorf("%s is required", name)
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", name, err)
	}
	if d <= 0 {
		return 0, fmt.Errorf("%s must be > 0", name)
	}
	return d, nil
}

func (c Config) Validate() error {
	if len(c.Workers) == 0 {
		return errors.New("workers must list at least one worker")
	}
	seen := make(map[string]struct{}, len(c.Workers))
	for i, w := range c.Workers {
		if w.ID == "" || strings.TrimSpace(w.ID) != w.ID || strings.ContainsAny(w.ID, " \t\r\n") {
			return fmt.Errorf("workers[%d].id must be non-empty and have no whitespace", i)
		}
		if _, ok := seen[w.ID]; ok {
			return fmt.Errorf("workers[%d].id duplicates %q", i, w.ID)
		}
		seen[w.ID] = struct{}{}
		if err := validateOrigin(w.URL); err != nil {
			return fmt.Errorf("workers[%d].url: %w", i, err)
		}
	}
	if c.Timeouts.Connect <= 0 || c.Timeouts.TimeToFirstByte <= 0 || c.Timeouts.Idle <= 0 {
		return errors.New("timeouts must be > 0")
	}
	if c.Health.Interval <= 0 || c.Health.Backoff <= 0 {
		return errors.New("health interval and backoff must be > 0")
	}
	if c.Health.FailuresToEject < 1 {
		return errors.New("health.failures_to_eject must be >= 1")
	}
	if c.Health.SuccessesToReinstate < 1 {
		return errors.New("health.successes_to_reinstate must be >= 1")
	}
	if !knownPolicy(c.Policy) {
		return fmt.Errorf("policy must be one of %s", policyNames())
	}
	if c.MaxRetries < 0 {
		return errors.New("max_retries must be >= 0")
	}
	if c.Shutdown <= 0 {
		return errors.New("shutdown must be > 0")
	}
	if c.StatsInterval <= 0 {
		return errors.New("stats.interval must be > 0")
	}
	if c.Load.Queue < 0 || c.Load.Prefill < 0 || c.Load.Pressure < 0 {
		return errors.New("load weights must be >= 0")
	}
	if c.MaxInflight < 0 {
		return errors.New("max_inflight must be >= 0")
	}
	if c.MaxInflightPerWorker < 0 {
		return errors.New("max_inflight_per_worker must be >= 0")
	}
	if c.QueueBudget < 0 {
		return errors.New("queue_budget must be >= 0")
	}
	if c.Prefix.ChunkChars < 1 {
		return errors.New("prefix.chunk_chars must be >= 1")
	}
	if c.Prefix.MinMatch < 1 {
		return errors.New("prefix.min_match must be >= 1")
	}
	if c.Prefix.AffinitySlack < 0 {
		return errors.New("prefix.affinity_slack must be >= 0")
	}
	if c.Prefix.MaxNodes < 1 {
		return errors.New("prefix.max_nodes must be >= 1")
	}
	if c.Prefix.TTL <= 0 {
		return errors.New("prefix.ttl must be > 0")
	}
	if c.Prefix.HashChars < 1 {
		return errors.New("prefix.hash_chars must be >= 1")
	}
	return nil
}

func defaultPrefix() Prefix {
	return Prefix{
		ChunkChars:    64,
		MinMatch:      1,
		AffinitySlack: 0,
		MaxNodes:      8192,
		TTL:           10 * time.Minute,
		HashChars:     256,
	}
}

func validateOrigin(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") || u.Opaque != "" {
		return errors.New("must be an absolute http(s) URL")
	}
	if u.User != nil {
		return errors.New("must not include user info")
	}
	if u.RawQuery != "" || u.Fragment != "" {
		return errors.New("must not include a query or fragment")
	}
	if u.Path != "" && u.Path != "/" {
		return errors.New("must not include a path")
	}
	return nil
}
