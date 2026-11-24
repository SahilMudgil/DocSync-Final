"""
Data models for DocSync (Pydantic v2).
Input: produced by the ingest, retrieval, drift and report stages.
Output: one RunResult per check, serialised to JSON for the CLI, CI and dashboard.
Every field that describes "what ran" (provider, model, backend) records the real value, never a label.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

Decision = Literal["MATCH", "DRIFT", "UNCERTAIN", "MODEL_ERROR"]


class Param(BaseModel):
    """One function parameter as written in the source (default kept as source text)."""

    name: str
    annotation: Optional[str] = None
    default: Optional[str] = None
    kind: Literal["positional", "vararg", "keyword_only", "kwarg"] = "positional"


class CodeSymbol(BaseModel):
    name: str
    kind: Literal["function", "method", "class"] = "function"
    file: str
    start_line: int
    end_line: int
    signature: str = ""
    code: str = ""
    docstring: Optional[str] = None
    params: List[Param] = Field(default_factory=list)
    raises: List[str] = Field(default_factory=list)
    returns: Optional[str] = None


class ChangedSymbol(BaseModel):
    symbol: CodeSymbol
    old_code: Optional[str] = None
    old_symbol: Optional[CodeSymbol] = None
    change_type: Literal["added", "modified", "deleted"] = "modified"
    # False when old and new code have the same AST (comments, blank lines, formatting only)
    contract_changed: bool = True


class DocChunk(BaseModel):
    id: str
    file: str
    start_line: int
    end_line: int
    kind: Literal["docstring", "md_section", "rst_section"] = "md_section"
    text: str
    mentioned_symbols: List[str] = Field(default_factory=list)
    code_blocks: List[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    file: str
    line: int
    snippet: str
    source: Literal["local", "sourcegraph"] = "local"
    score: float = 0.0


class EvidenceItem(BaseModel):
    id: str  # "E1" old code, "E2" new code, "E3".."E5" callers, "D1" doc
    kind: Literal["old_code", "new_code", "caller", "doc"]
    file: str
    start_line: int
    end_line: int
    text: str
    truncated: bool = False


class DriftDecision(BaseModel):
    decision: Decision
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    reason: str
    evidence_ids: List[str] = Field(default_factory=list)
    claims: List[Dict[str, str]] = Field(default_factory=list)
    repair_needed: bool = False
    source: Literal["rules", "llm", "ast"] = "rules"


class RepairSuggestion(BaseModel):
    doc_id: str
    new_text: str
    # Chunk-level diff for display; file_diff is a git-apply-able patch against the real file
    unified_diff: str
    file_diff: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    notes: str = ""
    needs_review: bool = False


class ExampleCheck(BaseModel):
    doc_id: str
    block_index: int
    syntax_ok: bool
    unknown_names: List[str] = Field(default_factory=list)
    details: List[str] = Field(default_factory=list)
    status: Literal["PASS", "WARN", "FAIL", "SKIPPED"] = "PASS"


class DriftItemResult(BaseModel):
    changed_symbol: ChangedSymbol
    candidate_doc: DocChunk
    decision: DriftDecision
    repair: Optional[RepairSuggestion] = None
    example_checks: List[ExampleCheck] = Field(default_factory=list)
    # Rank of the doc chunk in each retriever (1-based), for explainability
    retrieval_ranks: Dict[str, int] = Field(default_factory=dict)


class LLMUsage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    errors: int = 0
    by_model: Dict[str, int] = Field(default_factory=dict)  # calls answered per model (fallbacks show here)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class RunResult(BaseModel):
    run_id: str
    kind: Literal["check", "scan"] = "check"
    repo: str
    base: str
    head: str
    mode: Literal["fast", "full"]
    provider: str
    model: str
    retrieval_mode: str
    sourcegraph_used: bool = False
    prompt_versions: Dict[str, str] = Field(default_factory=dict)
    changed_symbols: List[ChangedSymbol] = Field(default_factory=list)
    items: List[DriftItemResult] = Field(default_factory=list)
    timings: Dict[str, float] = Field(default_factory=dict)
    token_usage: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    created_at: str = ""
    docsync_version: str = ""
