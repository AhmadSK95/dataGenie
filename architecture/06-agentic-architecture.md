# dataGenie — Agentic AI Architecture Consideration

## Why Agentic Architecture?

The current architecture (03-llm-orchestration.md) uses a **single LLM call per task** pattern:
- One call for intent classification
- One call for query planning
- One call for result summarization

This works for simple queries but **breaks down** for complex analytical tasks like:
- "Why did revenue drop in Q3?" (requires: identify the drop → find correlated factors → test hypotheses → synthesize)
- "Find all anomalies and explain the most important ones" (requires: run multiple detection methods → rank → explain each)
- "Compare this quarter to last quarter across all metrics" (requires: identify metrics → compute each → compare → prioritize findings)

An **agentic architecture** lets the system break complex questions into sub-tasks, execute them iteratively, and self-correct.

---

## Proposed: Hybrid Architecture (Direct + Agentic)

```
User Question
  │
  ├─ Simple? (single aggregation, filter, stat)
  │   └─ DIRECT PATH: Intent → QueryPlan → SQL → Result → Response
  │      (Current architecture — fast, single LLM call for planning)
  │
  └─ Complex? (multi-step reasoning, why/how, exploration)
      └─ AGENT PATH: Orchestrator Agent decomposes into sub-tasks
         ├─ Sub-task 1: Compute specific metric → tool call
         ├─ Sub-task 2: Run statistical test → tool call
         ├─ Sub-task 3: Check for related patterns → tool call
         ├─ Self-evaluate: Are results sufficient?
         │   ├─ No → Generate additional sub-tasks
         │   └─ Yes → Synthesize final answer
         └─ Assemble: Combine all results with full reasoning trace
```

### Complexity Router

```python
class ComplexityRouter:
    """Decide whether a question needs the direct path or the agent path."""

    COMPLEX_SIGNALS = [
        "why",              # Requires causal reasoning
        "how come",         # Causal
        "explain",          # May need multi-step
        "compare all",      # Broad scope
        "anomalies",        # Multiple detection methods
        "find patterns",    # Exploration
        "what changed",     # Temporal + causal
        "root cause",       # Multi-step diagnosis
        "predict",          # Forecasting pipeline
    ]

    async def route(self, question: str, dataset_context: dict) -> Literal["direct", "agent"]:
        # Heuristic check first (fast)
        question_lower = question.lower()
        if any(signal in question_lower for signal in self.COMPLEX_SIGNALS):
            return "agent"

        # LLM-based classification for ambiguous cases
        result = await llm.complete_structured(
            messages=[...],
            response_model=ComplexityAssessment,
        )
        return "agent" if result.complexity > 0.6 else "direct"
```

---

## Agent Design: Tool-Using ReAct Pattern

The agent follows the **ReAct** (Reasoning + Acting) pattern:

```
Think → Act (call a tool) → Observe (get result) → Think → Act → ... → Final Answer
```

### Available Tools for the Agent

The LLM agent can call these tools during its reasoning loop:

| Tool | What It Does | Example Use |
|------|-------------|-------------|
| `execute_sql(sql)` | Run SQL against the dataset | "SELECT AVG(revenue) FROM main WHERE region='North'" |
| `compute_stats(column, stat_type)` | Get statistics | "Get distribution of revenue column" |
| `correlation(col_a, col_b)` | Compute correlation | "Check if marketing_spend correlates with revenue" |
| `compare_groups(column, group_by)` | Compare segments | "Compare revenue across regions" |
| `detect_anomalies(column, method)` | Find outliers | "Find anomalies in revenue using IQR" |
| `trend_analysis(time_col, value_col)` | Analyze trends | "Check revenue trend over order_date" |
| `hypothesis_test(test_type, params)` | Run statistical test | "T-test: is North revenue significantly different from South?" |
| `generate_chart(chart_spec)` | Create visualization | "Bar chart of average revenue by region" |
| `get_column_info(column_name)` | Get column metadata | "What is the revenue column?" |
| `get_dataset_summary()` | Get dataset overview | "How many rows, what columns?" |

### Agent Loop (Pseudocode)

```python
class AnalyticsAgent:
    MAX_STEPS = 10  # Safety limit

    async def run(self, question: str, dataset_context: dict) -> AgentResponse:
        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": self.build_context(question, dataset_context)},
        ]

        steps: list[AgentStep] = []

        for step_num in range(self.MAX_STEPS):
            # Think: LLM decides next action
            response = await llm.complete(messages)

            # Parse: Extract tool call or final answer
            action = self.parse_action(response)

            if action.type == "final_answer":
                return self.assemble_response(action, steps)

            if action.type == "tool_call":
                # Act: Execute the tool
                tool_result = await self.execute_tool(action.tool, action.params)

                # Record step for reasoning trace
                steps.append(AgentStep(
                    thought=action.thought,
                    tool=action.tool,
                    params=action.params,
                    result_summary=self.summarize_result(tool_result),
                ))

                # Observe: Add result to conversation
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": f"Tool result: {tool_result}"})

        # Exceeded max steps — return what we have
        return self.assemble_partial_response(steps)
```

### Agent System Prompt

```
You are dataGenie's analytics agent. You answer complex analytical questions
by breaking them into steps and using tools.

AVAILABLE TOOLS:
{tool_descriptions}

PROCESS:
1. Think about what you need to find out
2. Call a tool to get data/results
3. Analyze the result
4. Decide if you need more information
5. When you have enough, provide your final answer

RULES:
- Always show your reasoning
- Use the minimum number of tool calls needed
- If a simple SQL query can answer the question, use execute_sql directly
- Cross-check surprising results with additional queries
- State assumptions and limitations
- Maximum 10 tool calls per question

OUTPUT YOUR THINKING as: Thought: <your reasoning>
OUTPUT TOOL CALLS as: Action: <tool_name>(<params>)
OUTPUT FINAL ANSWER as: Answer: <your response>
```

---

## How This Improves Explainability

The agentic approach is **naturally more explainable** because every step is recorded:

```json
{
  "question": "Why did revenue drop in Q3?",
  "reasoning_trace": {
    "steps": [
      {
        "thought": "First, let me verify that revenue actually dropped in Q3",
        "tool": "execute_sql",
        "sql": "SELECT quarter, SUM(revenue) FROM main GROUP BY quarter ORDER BY quarter",
        "result": "Q1: $1.2M, Q2: $1.4M, Q3: $0.9M, Q4: $1.1M",
        "finding": "Confirmed: Q3 revenue dropped 36% from Q2"
      },
      {
        "thought": "Let me check if this drop is across all regions or specific ones",
        "tool": "compare_groups",
        "params": {"column": "revenue", "group_by": "region", "filter": "quarter='Q3'"},
        "result": "North: -12%, South: -52%, East: -8%, West: -15%",
        "finding": "South region accounts for most of the drop (-52%)"
      },
      {
        "thought": "What happened in the South region in Q3? Let me check order counts",
        "tool": "execute_sql",
        "sql": "SELECT quarter, COUNT(*) as orders FROM main WHERE region='South' GROUP BY quarter",
        "result": "Q1: 450, Q2: 520, Q3: 180, Q4: 390",
        "finding": "Order volume in South dropped 65% in Q3"
      },
      {
        "thought": "Check if there's a product category driving this",
        "tool": "execute_sql",
        "sql": "SELECT product_category, SUM(revenue) as rev FROM main WHERE region='South' AND quarter='Q3' GROUP BY product_category ORDER BY rev DESC",
        "result": "Electronics: $80K (down from $300K), Clothing: $70K (stable)",
        "finding": "Electronics category in South collapsed — down 73%"
      }
    ],
    "conclusion": "Revenue dropped in Q3 primarily because of a 73% collapse in Electronics sales in the South region. Order volume in South dropped 65%. Other regions saw modest declines (8-15%). The issue appears to be South-region-specific and Electronics-category-specific."
  }
}
```

This is **dramatically better** than a single SQL query + summary. The user can see exactly how the system investigated the question.

---

## Implementation Plan

### Phase 1 MVP: Keep the Direct Path
- All simple queries use the current direct architecture (fast, predictable)
- This covers 80%+ of user questions

### Phase 1.5 (Post-MVP): Add Agent Path
- Implement the complexity router
- Build the tool-calling agent with ReAct pattern
- Add the agent step recording for explainability
- Complex questions automatically route to agent path

### Why Not Phase 1?
- The direct path needs to work perfectly first
- Agent loops are harder to debug and test
- Agentic adds latency (multiple LLM calls)
- We want the explainability format nailed down before adding agent complexity

### Migration Path
The architecture is designed so the agent path is **additive** — it doesn't replace the direct path, it wraps it. The agent's tools include `execute_sql` which is the same function the direct path uses. No breaking changes.

---

## Framework Options

| Framework | Pros | Cons | Recommendation |
|-----------|------|------|----------------|
| **Custom (no framework)** | Full control, minimal overhead, fits our tool interface perfectly | More code to write | **Phase 1.5 — start here** |
| **Claude Agent SDK** | Official Anthropic tool, well-integrated | Ties us to Claude | Evaluate for Phase 2 |
| **LangGraph** | Battle-tested state machines for agents | Heavy dependency, LangChain baggage | Skip |
| **CrewAI** | Multi-agent orchestration | Overkill for single-user analytics | Skip |
| **Instructor + manual loop** | Structured output at each step | What we already have, just add loop | **Best fit for Phase 1.5** |

### Recommended: Instructor + Manual ReAct Loop

We already use Instructor for structured output. The agent is just a loop:

```python
# This is essentially what we build in Phase 1.5
for step in range(MAX_STEPS):
    action = await llm.complete_structured(messages, response_model=AgentAction)
    if action.is_final:
        break
    result = await tools[action.tool_name].execute(action.params)
    messages.append(observation(result))
```

No new framework needed. Our existing LLM orchestrator + Instructor + tools = agent.

---

## Multi-Agent (Future — Phase 3)

For truly complex analysis, multiple specialized agents could collaborate:

```
Orchestrator Agent
  ├─ Data Quality Agent (checks data before analysis)
  ├─ Statistical Agent (runs appropriate tests)
  ├─ Visualization Agent (picks best chart, creates spec)
  ├─ Explanation Agent (translates findings to plain language)
  └─ Verification Agent (cross-checks results for consistency)
```

This is Phase 3 territory. For MVP and Phase 2, a single agent with multiple tools is sufficient.
