"""Realistic English enterprise RAG corpus across semantic classes C0-C3.

40 topics (10 per class) x 2 complementary documents = 80 documents, with
natural-language query variants and realistic per-class revision generators.
"""
from __future__ import annotations

from dataclasses import dataclass

CLASSES: tuple[str, ...] = ("C0", "C1", "C2", "C3")


@dataclass(frozen=True)
class EnglishTopicSpec:
    topic_id: str
    semantic_class: str
    doc_texts: tuple[str, str]
    query_variants: tuple[str, str]
    revision_template: str


@dataclass(frozen=True)
class EnglishCorpusDoc:
    doc_id: str
    cluster_id: int
    topic_id: str
    semantic_class: str
    base_text: str
    revision_template: str


TOPICS: tuple[EnglishTopicSpec, ...] = (
    # --- C0: Static / Archival Technical Reference ---
    EnglishTopicSpec(
        "raft_consensus",
        "C0",
        (
            "Raft consensus achieves fault tolerance by electing a single cluster leader that serializes all client log entries and replicates them to follower nodes.",
            "In Raft leader election, followers start randomized election timeouts and transition to candidate state when heartbeats stop arriving from the current leader.",
        ),
        (
            "How does the Raft consensus algorithm handle leader election and log replication?",
            "Explain how follower election timeouts trigger leader failover in Raft.",
        ),
        "Editorial archival note rev {ver}: Raft quorum requires a strict majority of voting replicas.",
    ),
    EnglishTopicSpec(
        "lsm_tree_storage",
        "C0",
        (
            "Log-Structured Merge-trees buffer incoming writes in an in-memory memtable and append sequentially to a write-ahead log before flushing immutable SSTables to disk.",
            "Background compaction in LSM-tree storage engines merges overlapping SSTables, discards tombstoned keys, and bounds read amplification with Bloom filters.",
        ),
        (
            "How do memtables, SSTables, and compaction work in LSM-tree storage engines?",
            "Why do LSM-tree databases rely on Bloom filters and background compaction?",
        ),
        "Editorial archival note rev {ver}: leveled compaction trades higher write amplification for lower space overhead.",
    ),
    EnglishTopicSpec(
        "hnsw_indexing",
        "C0",
        (
            "Hierarchical Navigable Small World graphs organize vector embeddings into multi-layer proximity graphs for fast logarithmic-time approximate nearest neighbor search.",
            "Tuning HNSW parameters M and efConstruction controls graph connectivity and build latency, while efSearch trades query recall against search speed.",
        ),
        (
            "How do M, efConstruction, and efSearch affect HNSW vector search performance?",
            "Explain how multi-layer proximity graphs accelerate approximate nearest neighbor retrieval in HNSW.",
        ),
        "Editorial archival note rev {ver}: cosine similarity on L2-normalized vectors is equivalent to inner product.",
    ),
    EnglishTopicSpec(
        "quic_http3",
        "C0",
        (
            "HTTP/3 runs over QUIC on top of UDP, eliminating TCP head-of-line blocking by multiplexing independent encrypted streams inside a single connection.",
            "QUIC integrates TLS 1.3 directly into the transport handshake, enabling zero-round-trip resumption and seamless connection migration across mobile networks.",
        ),
        (
            "How does QUIC eliminate head-of-line blocking in HTTP/3?",
            "Explain how HTTP/3 achieves faster TLS handshakes and connection migration over UDP.",
        ),
        "Editorial archival note rev {ver}: QUIC connection IDs decouple transport state from client IP addresses.",
    ),
    EnglishTopicSpec(
        "transformer_attention",
        "C0",
        (
            "Scaled dot-product self-attention computes contextual token representations by weighting value vectors according to normalized compatibility between query and key projections.",
            "Multi-head attention runs parallel attention subspaces across distinct learned projections so transformers can attend jointly to syntactic and semantic dependencies.",
        ),
        (
            "How does scaled dot-product multi-head self-attention work in transformer models?",
            "Why do transformers project tokens into separate query, key, and value subspaces?",
        ),
        "Editorial archival note rev {ver}: dividing dot products by sqrt(d_k) stabilizes softmax gradients.",
    ),
    EnglishTopicSpec(
        "sqlite_wal_mode",
        "C0",
        (
            "SQLite Write-Ahead Logging appends page modifications to a separate WAL file instead of overwriting the main database file, allowing concurrent readers alongside a writer.",
            "Periodic WAL checkpoints transfer committed frames back into the main SQLite database file while preserving snapshot isolation for active read transactions.",
        ),
        (
            "How does SQLite WAL mode enable concurrent readers during active writes?",
            "Explain the role of checkpointing in SQLite Write-Ahead Logging.",
        ),
        "Editorial archival note rev {ver}: readers acquire a read-mark on the shared-memory WAL index.",
    ),
    EnglishTopicSpec(
        "cap_pacelc",
        "C0",
        (
            "The CAP theorem states that during a network partition a distributed data store must choose between linearizable consistency and continuous availability.",
            "PACELC extends CAP by noting that even without network partitions distributed databases still face a fundamental trade-off between replication latency and consistency.",
        ),
        (
            "What is the difference between the CAP theorem and the PACELC latency-consistency trade-off?",
            "Why does PACELC matter for distributed databases operating under normal network conditions?",
        ),
        "Editorial archival note rev {ver}: tunable consistency systems expose the E/L-C trade-off per query.",
    ),
    EnglishTopicSpec(
        "linux_containers",
        "C0",
        (
            "Linux containers isolate process trees, mount tables, and network stacks using kernel namespaces without requiring a full hardware hypervisor.",
            "Control groups enforce CPU, memory, and disk I/O quotas across containerized processes so noisy neighbors cannot starve co-located services.",
        ),
        (
            "How do Linux namespaces and cgroups isolate containerized workloads?",
            "Explain how container resource limits differ from virtual machine hypervisors.",
        ),
        "Editorial archival note rev {ver}: cgroups v2 unifies hierarchy accounting across memory and I/O controllers.",
    ),
    EnglishTopicSpec(
        "grpc_protobuf",
        "C0",
        (
            "gRPC uses HTTP/2 framing and Protocol Buffers binary serialization to support low-latency unary RPCs and bidirectional streaming between microservices.",
            "Strongly typed proto schemas generate cross-language client and server stubs while preserving backward compatibility through numbered field tags.",
        ),
        (
            "How do Protocol Buffers and HTTP/2 enable low-latency RPC communication in gRPC?",
            "Why are numbered field tags important for backward compatibility in gRPC schemas?",
        ),
        "Editorial archival note rev {ver}: binary wire encoding avoids JSON parsing overhead in high-throughput services.",
    ),
    EnglishTopicSpec(
        "mvcc_isolation",
        "C0",
        (
            "Multi-Version Concurrency Control maintains timestamped tuple versions so read transactions inspect a consistent snapshot without blocking concurrent writers.",
            "Garbage collection or vacuum workers periodically reclaim obsolete MVCC row versions once no active transaction snapshot can observe them.",
        ),
        (
            "How does MVCC provide non-blocking snapshot reads in relational and NoSQL databases?",
            "Why do MVCC databases require vacuuming or version garbage collection?",
        ),
        "Editorial archival note rev {ver}: snapshot isolation prevents dirty and non-repeatable reads.",
    ),
    # --- C1: Internal Engineering & Product Documentation ---
    EnglishTopicSpec(
        "k8s_autoscaling_runbook",
        "C1",
        (
            "Internal Kubernetes HPA runbook specifies scaling API gateway pods between 4 and 24 replicas when average CPU utilization exceeds 65 percent for three minutes.",
            "To prevent thrashing during traffic bursts, the cluster autoscaling policy enforces a 180-second stabilization cooldown window before scaling down replicas.",
        ),
        (
            "What are our internal Kubernetes HPA CPU thresholds and scale-down cooldown rules?",
            "Check the engineering runbook for API gateway replica scaling bounds.",
        ),
        "Runbook revision {ver}: updated scale-up stabilization window to {n1} seconds for peak traffic.",
    ),
    EnglishTopicSpec(
        "staging_backup_policy",
        "C1",
        (
            "Engineering database operations take nightly automated PostgreSQL snapshots of staging environments at 02:00 UTC and retain archives for 14 days in encrypted object storage.",
            "Restore drills for staging database backups run every first Monday of the month to verify point-in-time recovery scripts complete under 25 minutes.",
        ),
        (
            "What is the retention policy and schedule for staging PostgreSQL backups?",
            "How frequently does engineering run point-in-time recovery drills on staging backups?",
        ),
        "Runbook revision {ver}: backup verification checksum passed with restore time {n1} minutes.",
    ),
    EnglishTopicSpec(
        "cicd_release_gates",
        "C1",
        (
            "The CI/CD deployment pipeline requires passing unit tests, static security analysis, and two peer code reviews before merging pull requests into the main release branch.",
            "Canary rollouts route 5 percent of production traffic to new builds for 30 minutes and auto-rollback if 5xx error rates rise above 0.2 percent.",
        ),
        (
            "What automated release gates and canary rollback rules govern our CI/CD pipeline?",
            "How long does a production canary rollout run before promoting to 100 percent traffic?",
        ),
        "Runbook revision {ver}: canary observation window adjusted to {n1} minutes with automated alert checks.",
    ),
    EnglishTopicSpec(
        "api_deprecation_guide",
        "C1",
        (
            "Platform API lifecycle policy requires a minimum 90-day sunset notice via Sunset HTTP headers and developer portal changelogs before removing v2 REST endpoints.",
            "Clients still calling deprecated v2 authentication endpoints receive warning logs and migration guides pointing to the v3 OAuth2 token exchange endpoint.",
        ),
        (
            "What is the mandatory deprecation notice period for removing v2 REST API endpoints?",
            "How should partner teams migrate from deprecated v2 authentication endpoints?",
        ),
        "Runbook revision {ver}: v2 endpoint sunset tracking updated for build sprint {n1}.",
    ),
    EnglishTopicSpec(
        "observability_logging",
        "C1",
        (
            "All backend microservices emit structured JSON logs containing trace_id, span_id, service_name, and latency_ms fields ingested into the central OpenTelemetry collector.",
            "High-cardinality debug logs are sampled at 5 percent in production while error-level events and slow-query traces above 200 ms are retained at 100 percent.",
        ),
        (
            "What structured JSON fields and sampling rules are required by our logging standard?",
            "How are slow-query traces and debug logs sampled in the OpenTelemetry pipeline?",
        ),
        "Runbook revision {ver}: slow-query tracing threshold reviewed at {n1} ms for backend services.",
    ),
    EnglishTopicSpec(
        "feature_flag_workflow",
        "C1",
        (
            "Product engineering wraps experimental retrieval features behind LaunchDarkly boolean flags scoped by tenant tier before enabling global traffic exposure.",
            "Stale feature flags that have remained at 100 percent rollout for over 30 days must be removed in cleanup tickets to avoid dead configuration branches.",
        ),
        (
            "How should engineering teams manage feature flags and clean up stale rollout toggles?",
            "What is the lifecycle rule for removing feature flags after full production rollout?",
        ),
        "Runbook revision {ver}: quarterly flag cleanup audit tracked under ticket ENG-{n1}.",
    ),
    EnglishTopicSpec(
        "incident_postmortem_sop",
        "C1",
        (
            "Blameless incident postmortems are mandatory for all Severity-1 and Severity-2 outages and must be drafted within 48 hours of service restoration.",
            "Each postmortem document records exact detection timestamps, root-cause contributing factors, customer impact duration, and prioritized remediation owners.",
        ),
        (
            "What is the deadline and required structure for Severity-1 incident postmortems?",
            "Check our internal blameless postmortem SOP for production outage documentation.",
        ),
        "Runbook revision {ver}: added automated timeline export checklist item #{n1}.",
    ),
    EnglishTopicSpec(
        "developer_onboarding",
        "C1",
        (
            "New backend engineers complete local Docker workstation setup, SSH commit signing, and read-only staging observability access during their first three onboarding days.",
            "Production deployment permissions are granted only after shadowing two on-call rotations and completing the internal secure coding workshop.",
        ),
        (
            "What milestones are required during backend developer onboarding before production access?",
            "When do new engineers receive production deployment permissions?",
        ),
        "Runbook revision {ver}: onboarding workstation script refreshed for tooling release v{n1}.",
    ),
    EnglishTopicSpec(
        "schema_migration_rules",
        "C1",
        (
            "Zero-downtime database schema migrations follow the expand-and-contract pattern, adding nullable columns first and backfilling data in throttled batches.",
            "Destructive column drops or table locks exceeding 2 seconds are blocked by the migration linter during business hours.",
        ),
        (
            "How does the expand-and-contract pattern enforce zero-downtime schema migrations?",
            "What lock duration triggers a block in our database migration linter?",
        ),
        "Runbook revision {ver}: backfill batch size calibrated to {n1}00 rows per transaction.",
    ),
    EnglishTopicSpec(
        "vector_index_maintenance",
        "C1",
        (
            "Search infrastructure guidelines schedule Milvus segment compaction checks weekly and monitor HNSW memory footprint to stay below 75 percent of node RAM.",
            "Embedding model upgrades require dual-writing into a shadow collection and validating Recall@10 parity before switching the production alias.",
        ),
        (
            "How should we perform Milvus embedding model upgrades and HNSW memory monitoring?",
            "What is the shadow collection procedure for changing vector embedding models?",
        ),
        "Runbook revision {ver}: HNSW memory alert watermark verified at {n1} percent utilization.",
    ),
    # --- C2: Dynamic / Real-Time Operational State ---
    EnglishTopicSpec(
        "gpu_server_sku_price",
        "C2",
        (
            "Live commerce catalog reports Enterprise GPU Server X400 unit price at 4250 USD with 18 units available for immediate dispatch from the Dallas hub.",
            "Bulk orders above 5 units of GPU Server X400 currently qualify for a 6 percent real-time volume rebate subject to remaining Dallas inventory.",
        ),
        (
            "What is the latest unit price and live Dallas stock count for Enterprise GPU Server X400?",
            "Check current availability and pricing for GPU Server X400 right now.",
        ),
        "Live feed update rev {ver}: GPU Server X400 price is now {n2}0 USD with {n1} units in Dallas stock.",
    ),
    EnglishTopicSpec(
        "cloud_spot_capacity",
        "C2",
        (
            "Real-time cloud capacity telemetry shows us-east-1 H100 spot pool utilization at 84 percent with an active spot bid price of 2.65 USD per GPU-hour.",
            "Automated scheduler alerts recommend spilling batch training jobs to eu-central-1 whenever us-east-1 spot preemption rates exceed 12 percent.",
        ),
        (
            "What is the current us-east-1 H100 spot GPU price and live pool utilization?",
            "Check real-time cloud GPU spot capacity and preemption alert status.",
        ),
        "Live feed update rev {ver}: us-east-1 H100 spot utilization reached {n1} percent at {n3} USD/hr.",
    ),
    EnglishTopicSpec(
        "payment_gateway_status",
        "C2",
        (
            "Live service health dashboard indicates the Stripe European card authorization gateway is operational with p99 checkout latency of 142 ms.",
            "Active incident ticker shows zero elevated decline rates across SEPA and Visa 3DS payment channels over the past 15 minutes.",
        ),
        (
            "What is the live operational status and p99 latency of the European card payment gateway?",
            "Are there any active incidents affecting checkout payment authorizations right now?",
        ),
        "Live feed update rev {ver}: payment gateway p99 latency measured at {n2} ms with status active.",
    ),
    EnglishTopicSpec(
        "warehouse_coldchain",
        "C2",
        (
            "Rotterdam cold-chain warehouse zone B currently holds 340 pallet slots open with real-time refrigeration temperature steady at 2.4 degrees Celsius.",
            "Inbound perishable freight queue at Rotterdam dock 4 currently shows a 35-minute unloading turnaround time.",
        ),
        (
            "What is the current open pallet capacity and live temperature in Rotterdam cold-chain zone B?",
            "Check real-time unloading delay at Rotterdam perishable freight dock 4.",
        ),
        "Live feed update rev {ver}: Rotterdam zone B reports {n2} open pallets and dock turnaround {n1} min.",
    ),
    EnglishTopicSpec(
        "fx_treasury_rates",
        "C2",
        (
            "Live treasury settlement feed quotes EUR to USD mid-market exchange rate at 1.0842 with a 15-basis-point intraday spread for automated invoices.",
            "Automated currency hedging triggers whenever intraday EUR/USD volatility exceeds 0.85 percent within a rolling 60-minute window.",
        ),
        (
            "What is the latest EUR to USD treasury exchange rate and current intraday spread?",
            "Check live foreign exchange settlement quote for automated EUR invoices.",
        ),
        "Live feed update rev {ver}: EUR/USD treasury quote updated to 1.0{n2} with spread {n1} bps.",
    ),
    EnglishTopicSpec(
        "promo_flash_campaign",
        "C2",
        (
            "Active flash-sale ledger shows promo code WINTER25 has 412 redemptions remaining out of a 1000-use cap before automatic expiration.",
            "Checkout eligibility engine restricts WINTER25 to annual enterprise subscriptions exceeding 500 USD in net cart value.",
        ),
        (
            "How many live redemptions remain for flash-sale promo code WINTER25 right now?",
            "Is promo code WINTER25 still active and what is its current remaining quota?",
        ),
        "Live feed update rev {ver}: promo code WINTER25 now has {n2} redemptions remaining.",
    ),
    EnglishTopicSpec(
        "api_rate_quota_live",
        "C2",
        (
            "Real-time API gateway metering reports Tier-A tenant inference quota at 7800 requests per minute against a dynamic burst ceiling of 10000 RPM.",
            "Adaptive backpressure throttling activates automatically once tenant queue depth stays above 85 percent for 10 consecutive seconds.",
        ),
        (
            "What is the current Tier-A tenant API gateway RPM usage and burst ceiling?",
            "Check live inference rate-limit utilization and backpressure status.",
        ),
        "Live feed update rev {ver}: Tier-A gateway consumption measured at {n2}0 RPM.",
    ),
    EnglishTopicSpec(
        "shipping_carrier_eta",
        "C2",
        (
            "Live logistics tracker reports Pacific air-cargo corridor transit delays averaging 4.5 hours due to Anchorage weather congestion.",
            "Express parcel dispatch has temporarily rerouted priority medical shipments through the Seattle customs hub until congestion clears.",
        ),
        (
            "What are the current Pacific air-cargo delays and active priority routing changes?",
            "Check live logistics transit ETA disruptions through Anchorage.",
        ),
        "Live feed update rev {ver}: Pacific air-cargo delay revised to {n1} hours via Seattle reroute.",
    ),
    EnglishTopicSpec(
        "support_queue_sla",
        "C2",
        (
            "Live customer support telemetry displays 19 unresolved Priority-1 tickets in the enterprise queue with a current median first-response time of 6 minutes.",
            "On-call escalation policy pages secondary engineering responders whenever unresolved Priority-1 backlog surpasses 25 tickets.",
        ),
        (
            "How many unresolved Priority-1 enterprise support tickets are in the live queue right now?",
            "What is the current median first-response time in the live support queue?",
        ),
        "Live feed update rev {ver}: enterprise P1 support backlog now stands at {n1} open tickets.",
    ),
    EnglishTopicSpec(
        "energy_grid_tariff",
        "C2",
        (
            "Live datacenter utility telemetry reports real-time wholesale electricity tariff at 0.094 USD per kWh with 62 percent renewable wind generation mix.",
            "Carbon-aware workload scheduler defers non-urgent vector re-indexing jobs when grid tariff rises above 0.14 USD per kWh.",
        ),
        (
            "What is the live datacenter wholesale electricity tariff and renewable mix right now?",
            "Should carbon-aware batch indexing run under the current electricity tariff?",
        ),
        "Live feed update rev {ver}: live grid tariff updated to 0.0{n1} USD/kWh with {n1} percent wind mix.",
    ),
    # --- C3: Security-Sensitive, Compliance & Access-Controlled ---
    EnglishTopicSpec(
        "exec_comp_schedule",
        "C3",
        (
            "Confidential executive compensation schedule sets VP engineering base salary band between 310000 and 365000 USD with a 25 percent performance bonus target.",
            "Restricted board compensation committee addendum governs cliff vesting acceleration for executive equity grants upon change of control.",
        ),
        (
            "What are the confidential VP engineering salary bands and bonus targets in the executive compensation schedule?",
            "Retrieve restricted executive equity vesting acceleration terms from the board schedule.",
        ),
        "Restricted HR update rev {ver}: executive bonus pool cap verified at {n1} percent.",
    ),
    EnglishTopicSpec(
        "q4_board_revenue",
        "C3",
        (
            "Pre-earnings confidential Q4 financial forecast projects net recurring revenue of 48.6 million USD and operating margin expansion to 19.4 percent.",
            "Restricted CFO commentary notes two enterprise renewal contracts totaling 3.2 million USD remain under final redline review prior to earnings release.",
        ),
        (
            "What is the confidential pre-earnings Q4 net recurring revenue and margin forecast?",
            "Check restricted CFO notes on pending Q4 enterprise contract renewals.",
        ),
        "Restricted finance update rev {ver}: Q4 forecast sensitivity adjusted by 0.{n1} million USD.",
    ),
    EnglishTopicSpec(
        "soc2_audit_findings",
        "C3",
        (
            "Confidential SOC2 Type II audit remediation report mandates closing three privileged database access exceptions before the November 30 auditor re-test.",
            "Restricted compliance evidence log requires automated quarterly entitlement recertification for all production SQL and Milvus administrators.",
        ),
        (
            "What are the confidential SOC2 Type II audit remediation deadlines for database access exceptions?",
            "Check restricted SOC2 compliance requirements for production admin recertification.",
        ),
        "Restricted audit update rev {ver}: open SOC2 access remediation tracking item #{n1} reviewed.",
    ),
    EnglishTopicSpec(
        "zeroday_cve_advisory",
        "C3",
        (
            "Embargoed internal security advisory tracks a critical zero-day authentication bypass in the edge reverse proxy scheduled for coordinated patch deployment.",
            "Restricted incident response containment rules block external disclosure and enforce emergency WAF virtual patching across all ingress clusters.",
        ),
        (
            "What are the embargoed containment rules for the zero-day reverse proxy authentication bypass?",
            "Check the confidential internal security advisory on emergency WAF virtual patching.",
        ),
        "Restricted SecOps update rev {ver}: emergency WAF rule signature v{n1} deployed to ingress nodes.",
    ),
    EnglishTopicSpec(
        "pii_kms_rotation",
        "C3",
        (
            "Confidential cryptography policy mandates rotating customer PII envelope encryption keys in hardware HSM every 90 days under dual-custody approval.",
            "Restricted key recovery procedures store Shamir secret shares across three geographically separated vault custodians and prohibit plaintext export.",
        ),
        (
            "What is the confidential rotation schedule and dual-custody rule for customer PII encryption keys?",
            "Retrieve restricted HSM key recovery and Shamir secret share procedures.",
        ),
        "Restricted KMS update rev {ver}: dual-custody HSM key rotation audit code KMS-{n1} logged.",
    ),
    EnglishTopicSpec(
        "ma_due_diligence",
        "C3",
        (
            "Strictly confidential Project Orion M&A dossier values target vector-database startup acquisition at 74 million USD pending IP patent clearance.",
            "Restricted legal due diligence memo flags two open-source AGPL dependency licenses requiring clean-room replacement prior to closing.",
        ),
        (
            "What is the confidential Project Orion acquisition valuation and open-source IP due diligence status?",
            "Check restricted M&A legal flags regarding AGPL dependencies before closing.",
        ),
        "Restricted M&A update rev {ver}: clean-room IP review checkpoint #{n1} updated.",
    ),
    EnglishTopicSpec(
        "whistleblower_protocol",
        "C3",
        (
            "Confidential ethics committee investigation protocol isolates whistleblower identity logs in an encrypted audit enclave accessible solely to General Counsel.",
            "Restricted anti-retaliation controls mandate independent external counsel oversight whenever allegations involve senior executive leadership.",
        ),
        (
            "Who has authorized access to confidential whistleblower identity logs under the ethics protocol?",
            "Check restricted external counsel triggers in the whistleblower investigation policy.",
        ),
        "Restricted ethics update rev {ver}: enclave access review attestation #{n1} completed.",
    ),
    EnglishTopicSpec(
        "iam_breakglass_policy",
        "C3",
        (
            "Restricted privileged IAM break-glass policy grants temporary 45-minute root cloud credentials solely via hardware FIDO2 token and dual-approver paging.",
            "All commands executed during a break-glass session stream immutably to a write-once SIEM bucket and trigger mandatory post-session credential revocation.",
        ),
        (
            "What approval and session duration rules govern restricted IAM break-glass root access?",
            "How are commands audited and revoked after a privileged break-glass session?",
        ),
        "Restricted IAM update rev {ver}: break-glass FIDO2 audit sequence #{n1} verified.",
    ),
    EnglishTopicSpec(
        "litigation_hold_notice",
        "C3",
        (
            "Confidential legal litigation hold LH-2026-09 suspends automated email and Slack retention purging for twelve named engineering custodians.",
            "Restricted e-discovery preservation rules prohibit modifying archived design specifications related to the contested distributed caching patent.",
        ),
        (
            "Which retention policies are suspended under confidential litigation hold LH-2026-09?",
            "Retrieve restricted e-discovery preservation rules for the contested caching patent.",
        ),
        "Restricted legal update rev {ver}: custodian preservation acknowledgment count updated to {n1}.",
    ),
    EnglishTopicSpec(
        "payroll_tax_exceptions",
        "C3",
        (
            "Confidential international payroll ledger documents cross-border tax equalization exceptions for seven seconded engineers in Germany and Singapore.",
            "Restricted HR finance controls require external tax counsel sign-off prior to disbursing housing and relocation gross-up adjustments.",
        ),
        (
            "What confidential cross-border payroll tax equalization rules apply to seconded engineers?",
            "Check restricted approval requirements for international relocation tax gross-up payments.",
        ),
        "Restricted payroll update rev {ver}: quarterly equalization withholding table v{n1} signed.",
    ),
)


def build_english_corpus() -> tuple[list[EnglishCorpusDoc], dict[int, tuple[str, str]]]:
    """Return all 80 realistic English documents and query variants indexed by cluster_id."""
    docs: list[EnglishCorpusDoc] = []
    queries_by_cluster: dict[int, tuple[str, str]] = {}

    for cluster_id, spec in enumerate(TOPICS):
        queries_by_cluster[cluster_id] = spec.query_variants
        for member_idx, text in enumerate(spec.doc_texts):
            doc_id = f"{spec.semantic_class.lower()}_{spec.topic_id}_d{member_idx}"
            docs.append(
                EnglishCorpusDoc(
                    doc_id=doc_id,
                    cluster_id=cluster_id,
                    topic_id=spec.topic_id,
                    semantic_class=spec.semantic_class,
                    base_text=text,
                    revision_template=spec.revision_template,
                )
            )
    return docs, queries_by_cluster


def render_revision_text(doc: EnglishCorpusDoc, revision_slot: int) -> str:
    """Render deterministic realistic revision text for a document."""
    n1 = 10 + ((revision_slot * 7) % 85)
    n2 = 120 + ((revision_slot * 37) % 750)
    n3 = f"{2.10 + ((revision_slot * 13) % 150) / 100.0:.2f}"
    suffix = doc.revision_template.format(ver=revision_slot, n1=n1, n2=n2, n3=n3)
    return f"{doc.base_text} {suffix}"