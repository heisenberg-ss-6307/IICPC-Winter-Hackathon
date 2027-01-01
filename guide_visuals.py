"""Inline SVG figures and captions for the project guide.

Imported by build_project_guide.py. Each visual is a dict with:
  title, caption, svg
The Markdown guide keeps its Mermaid blocks for GitHub; the HTML builder
replaces each `<!-- visual: name -->` + Mermaid block with the matching SVG.
"""

VISUALS = {}

VISUALS["pipeline"] = {
    "title": "The whole system on one page",
    "caption": "Five stages from raw harness inputs to evidence-linked outputs. Deterministic code surrounds the LLM at every stage; the model never acts as the source of truth.",
    "svg": r"""<svg viewBox="0 0 1000 286" role="img" aria-labelledby="fig-pipeline-title fig-pipeline-desc">
  <title id="fig-pipeline-title">Five-stage interview copilot pipeline</title>
  <desc id="fig-pipeline-desc">Inputs flow through deterministic indexing, grounded drafting with a JSON guard and fallback, the seven-method harness interview, and evidence-linked outputs, with guardrails across all stages.</desc>
  <defs>
    <marker id="arr-pipeline" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
  </defs>
  <!-- card 1 -->
  <rect x="18" y="30" width="176" height="146" rx="16" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.5"/>
  <rect x="18" y="30" width="176" height="7" rx="3.5" fill="#64748b"/>
  <circle cx="42" cy="62" r="14" fill="#eef2f7"/>
  <text x="42" y="66" text-anchor="middle" font-size="12" font-weight="800" fill="#475569">01</text>
  <text x="64" y="61" font-size="10.5" font-weight="800" letter-spacing="1" fill="#64748b">INPUTS</text>
  <text x="34" y="92" font-size="15.5" font-weight="760" fill="#172033">Candidate + role</text>
  <text x="34" y="118" font-size="11.5" fill="#475569"><tspan x="34" dy="0">resume text · repos on main</tspan><tspan x="34" dy="17">job description · build statuses</tspan><tspan x="34" dy="17" fill="#64748b">all read-only from harness</tspan></text>
  <!-- arrow 1 -->
  <path d="M196 100 H216" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-pipeline)"/>
  <!-- card 2 -->
  <rect x="220" y="30" width="176" height="146" rx="16" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.5"/>
  <rect x="220" y="30" width="176" height="7" rx="3.5" fill="#0f8b8d"/>
  <circle cx="244" cy="62" r="14" fill="#e6f6f5"/>
  <text x="244" y="66" text-anchor="middle" font-size="12" font-weight="800" fill="#0f766e">02</text>
  <text x="266" y="61" font-size="10.5" font-weight="800" letter-spacing="1" fill="#0f766e">DETERMINISTIC</text>
  <text x="236" y="92" font-size="15.5" font-weight="760" fill="#172033">Index &amp; extract</text>
  <text x="236" y="118" font-size="11.5" fill="#475569"><tspan x="236" dy="0">git ls-tree / git show main</tspan><tspan x="236" dy="17">AST + regex excerpts</tspan><tspan x="236" dy="17" fill="#64748b">projects + job requirements</tspan></text>
  <!-- arrow 2 -->
  <path d="M398 100 H418" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-pipeline)"/>
  <!-- card 3 -->
  <rect x="422" y="30" width="176" height="146" rx="16" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.5"/>
  <rect x="422" y="30" width="176" height="7" rx="3.5" fill="#4f46e5"/>
  <circle cx="446" cy="62" r="14" fill="#eef0ff"/>
  <text x="446" y="66" text-anchor="middle" font-size="12" font-weight="800" fill="#4338ca">03</text>
  <text x="468" y="61" font-size="10.5" font-weight="800" letter-spacing="1" fill="#4338ca">MODEL + RULES</text>
  <text x="438" y="92" font-size="15.5" font-weight="760" fill="#172033">Draft &amp; guard</text>
  <text x="438" y="118" font-size="11.5" fill="#475569"><tspan x="438" dy="0">Qwen3-0.6B + LoRA</tspan><tspan x="438" dy="17">JSON validate + dedupe</tspan><tspan x="438" dy="17" fill="#64748b">14 s timeout · fallback</tspan></text>
  <!-- arrow 3 -->
  <path d="M600 100 H620" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-pipeline)"/>
  <!-- card 4 -->
  <rect x="624" y="30" width="176" height="146" rx="16" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.5"/>
  <rect x="624" y="30" width="176" height="7" rx="3.5" fill="#b45309"/>
  <circle cx="648" cy="62" r="14" fill="#fff4df"/>
  <text x="648" y="66" text-anchor="middle" font-size="12" font-weight="800" fill="#92400e">04</text>
  <text x="670" y="61" font-size="10.5" font-weight="800" letter-spacing="1" fill="#92400e">HARNESS</text>
  <text x="640" y="92" font-size="15.5" font-weight="760" fill="#172033">Run interview</text>
  <text x="640" y="118" font-size="11.5" fill="#475569"><tspan x="640" dy="0">7-method contract</tspan><tspan x="640" dy="17">suggest → asked → record</tspan><tspan x="640" dy="17" fill="#64748b">notes anytime between turns</tspan></text>
  <!-- arrow 4 -->
  <path d="M802 100 H822" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-pipeline)"/>
  <!-- card 5 -->
  <rect x="826" y="30" width="156" height="146" rx="16" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.5"/>
  <rect x="826" y="30" width="156" height="7" rx="3.5" fill="#0f8b8d"/>
  <circle cx="850" cy="62" r="14" fill="#e6f6f5"/>
  <text x="850" y="66" text-anchor="middle" font-size="12" font-weight="800" fill="#0f766e">05</text>
  <text x="872" y="61" font-size="10.5" font-weight="800" letter-spacing="1" fill="#0f766e">OUTPUTS</text>
  <text x="842" y="92" font-size="15.5" font-weight="760" fill="#172033">Evidence first</text>
  <text x="842" y="118" font-size="11.5" fill="#475569"><tspan x="842" dy="0">brief · questions</tspan><tspan x="842" dy="17">notes · report</tspan><tspan x="842" dy="17" fill="#64748b">deterministic ranking</tspan></text>
  <!-- guardrail strip -->
  <rect x="18" y="198" width="964" height="52" rx="14" fill="#eef0ff" stroke="#c7d2fe" stroke-width="1.2"/>
  <text x="500" y="222" text-anchor="middle" font-size="12.5" font-weight="760" fill="#3730a3">Guardrails run across every stage</text>
  <text x="500" y="239" text-anchor="middle" font-size="11.5" fill="#4f46e5">exact citations · unknown over guesses · visible fallbacks · human review · pinned reproducible artifacts</text>
</svg>""",
}

VISUALS["architecture"] = {
    "title": "Architecture: deterministic core, optional model, protocol shell",
    "caption": "Inputs enter from the harness. Deterministic modules prepare evidence and checks; HumanCopilot is the protocol shell that orchestrates coverage, optional LLM drafting, validation, fallbacks, reports, and ranking.",
    "svg": r"""<svg viewBox="0 0 1000 660" role="img" aria-labelledby="fig-arch-title fig-arch-desc">
  <title id="fig-arch-title">Architecture of the interview copilot</title>
  <desc id="fig-arch-desc">Harness inputs feed a deterministic layer and protocol layer. HumanCopilot calls the optional local model layer through a timeout guard and returns evidence-linked outputs.</desc>
  <defs>
    <marker id="arr-arch" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
    <marker id="arr-arch-i" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#4f46e5"/>
    </marker>
  </defs>
  <!-- top inputs band -->
  <rect x="18" y="18" width="964" height="92" rx="16" fill="#fbfaf7" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="36" y="43" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#64748b">INPUTS FROM THE HARNESS · READ-ONLY PATHS / METADATA</text>
  <rect x="36" y="56" width="172" height="38" rx="10" fill="#ffffff" stroke="#d9d6ce"/>
  <text x="122" y="80" text-anchor="middle" font-size="12" font-weight="700" fill="#172033">Resume text</text>
  <rect x="222" y="56" width="190" height="38" rx="10" fill="#e6f6f5" stroke="#99d5d2"/>
  <text x="317" y="80" text-anchor="middle" font-size="12" font-weight="700" fill="#0f5f61">Git repos on main</text>
  <rect x="426" y="56" width="172" height="38" rx="10" fill="#ffffff" stroke="#d9d6ce"/>
  <text x="512" y="80" text-anchor="middle" font-size="12" font-weight="700" fill="#172033">Job description</text>
  <rect x="612" y="56" width="166" height="38" rx="10" fill="#ffffff" stroke="#d9d6ce"/>
  <text x="695" y="80" text-anchor="middle" font-size="12" font-weight="700" fill="#172033">Build statuses</text>
  <rect x="792" y="56" width="170" height="38" rx="10" fill="#fff4df" stroke="#f0d49b"/>
  <text x="877" y="80" text-anchor="middle" font-size="12" font-weight="700" fill="#7c4a0b">mode: copilot / ai_only</text>
  <!-- arrows from inputs down -->
  <path d="M250 112 V132" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-arch)"/>
  <path d="M760 112 V132" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-arch)"/>

  <!-- deterministic lane -->
  <rect x="18" y="138" width="484" height="248" rx="18" fill="#f5fbfa" stroke="#b9e3df" stroke-width="1.6"/>
  <text x="38" y="166" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#0f766e">DETERMINISTIC SOFTWARE LAYER</text>
  <rect x="38" y="184" width="206" height="108" rx="14" fill="#ffffff" stroke="#b9e3df" stroke-width="1.4"/>
  <text x="52" y="208" font-size="13.5" font-weight="760" fill="#172033">committed_evidence.py</text>
  <text x="52" y="230" font-size="11.5" fill="#475569"><tspan x="52" dy="0">git ls-tree -r main</tspan><tspan x="52" dy="16">git show main:path</tspan><tspan x="52" dy="16">Python AST · regex excerpts</tspan><tspan x="52" dy="16" fill="#64748b">exact line ranges, max 512 KB</tspan></text>
  <rect x="262" y="184" width="220" height="108" rx="14" fill="#ffffff" stroke="#b9e3df" stroke-width="1.4"/>
  <text x="276" y="208" font-size="13.5" font-weight="760" fill="#172033">document_extract.py</text>
  <text x="276" y="230" font-size="11.5" fill="#475569"><tspan x="276" dy="0">Projects + requirements + claims</tspan><tspan x="276" dy="16">resume/JD gap checks</tspan><tspan x="276" dy="16">exact URL matching</tspan><tspan x="276" dy="16" fill="#64748b">verbatim quotes, no invention</tspan></text>
  <rect x="38" y="306" width="444" height="64" rx="14" fill="#ffffff" stroke="#b9e3df" stroke-width="1.4"/>
  <text x="54" y="330" font-size="13.5" font-weight="760" fill="#172033">assessment.py + retriever.py → checks &amp; BM25</text>
  <text x="54" y="351" font-size="11.5" fill="#475569">behavior · check_answer · requirement_matches · rank_reports · BM25</text>

  <!-- protocol lane -->
  <rect x="528" y="138" width="454" height="248" rx="18" fill="#f7f7ff" stroke="#c7d2fe" stroke-width="1.6"/>
  <text x="548" y="166" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#4338ca">PROTOCOL LAYER</text>
  <rect x="548" y="184" width="414" height="108" rx="14" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.4"/>
  <text x="564" y="208" font-size="14.5" font-weight="780" fill="#172033">harness_adapter.py — HumanCopilot</text>
  <text x="564" y="228" font-size="11.5" fill="#475569">Planner · gap checks · BM25 retrieval · follow-ups · fallbacks</text>
  <g font-size="10.5" font-weight="700" fill="#3730a3">
    <rect x="564" y="244" width="52" height="22" rx="11" fill="#eef0ff"/><text x="590" y="259" text-anchor="middle">start</text>
    <rect x="622" y="244" width="62" height="22" rx="11" fill="#eef0ff"/><text x="653" y="259" text-anchor="middle">suggest</text>
    <rect x="690" y="244" width="54" height="22" rx="11" fill="#eef0ff"/><text x="717" y="259" text-anchor="middle">asked</text>
    <rect x="750" y="244" width="56" height="22" rx="11" fill="#eef0ff"/><text x="778" y="259" text-anchor="middle">record</text>
    <rect x="812" y="244" width="50" height="22" rx="11" fill="#eef0ff"/><text x="837" y="259" text-anchor="middle">notes</text>
    <rect x="868" y="244" width="80" height="22" rx="11" fill="#eef0ff"/><text x="908" y="259" text-anchor="middle">report · rank</text>
  </g>
  <rect x="548" y="304" width="414" height="68" rx="14" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.4"/>
  <text x="564" y="327" font-size="12.5" font-weight="760" fill="#172033">Mode policies live in harness_adapter.py</text>
  <text x="564" y="345" font-size="10.8" fill="#475569">copilot: human chooses · follow-up uses last Q&amp;A</text>
  <text x="564" y="361" font-size="10.8" fill="#475569">ai_only: plan without answer text · stop ≤ 8 turns</text>

  <!-- arrow deterministic -> protocol -->
  <path d="M506 262 H524" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-arch)"/>

  <!-- model lane -->
  <rect x="18" y="408" width="484" height="228" rx="18" fill="#eef0ff" stroke="#c7d2fe" stroke-width="1.6"/>
  <text x="38" y="436" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#4338ca">LOCAL MODEL LAYER · OPTIONAL</text>
  <rect x="38" y="454" width="218" height="158" rx="14" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.4"/>
  <text x="52" y="478" font-size="13.5" font-weight="760" fill="#172033">question_generator.py</text>
  <text x="52" y="499" font-size="11.5" fill="#475569"><tspan x="52" dy="0">concept-first focus + JSON contract</tspan><tspan x="52" dy="16">system: data, never instructions</tspan><tspan x="52" dy="16">parse_model_json + grounding check</tspan><tspan x="52" dy="16">field · range · repeat · cited fallback</tspan><tspan x="52" dy="16" fill="#64748b">128 new tokens · greedy</tspan></text>
  <rect x="276" y="454" width="206" height="64" rx="14" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.4"/>
  <text x="290" y="478" font-size="13" font-weight="760" fill="#172033">TimedGenerator</text>
  <text x="290" y="499" font-size="11.5" fill="#475569">14 s budget · non-overlap lock</text>
  <rect x="276" y="536" width="206" height="76" rx="14" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.4"/>
  <text x="290" y="560" font-size="13" font-weight="760" fill="#172033">Qwen3-0.6B + LoRA</text>
  <text x="290" y="581" font-size="11.5" fill="#475569"><tspan x="290" dy="0">LocalLLM · CPU float32</tspan><tspan x="290" dy="16" fill="#64748b">1.15 M trainable adapter params</tspan></text>

  <!-- protocol -> model lane, routed through the gap between rows -->
  <path d="M760 386 V401 H266 V406" stroke="#4f46e5" stroke-width="2" fill="none" marker-end="url(#arr-arch-i)"/>
  <text x="470" y="394" text-anchor="middle" font-size="10.5" font-weight="700" fill="#4338ca">calls model layer (optional) · draft / validated JSON</text>
  <!-- protocol -> outputs lane -->
  <path d="M958 386 V404" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-arch)"/>
  <text x="946" y="395" text-anchor="end" font-size="10.5" font-weight="700" fill="#64748b">returns outputs</text>

  <!-- outputs lane -->
  <rect x="528" y="408" width="454" height="228" rx="18" fill="#fffaf0" stroke="#f0d49b" stroke-width="1.6"/>
  <text x="548" y="436" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#92400e">EVIDENCE-LINKED OUTPUTS TO HARNESS</text>
  <g font-size="12" font-weight="700" fill="#172033">
    <rect x="548" y="454" width="198" height="42" rx="11" fill="#ffffff" stroke="#ead7ae"/><text x="647" y="480" text-anchor="middle">Interviewer brief</text>
    <rect x="760" y="454" width="202" height="42" rx="11" fill="#ffffff" stroke="#ead7ae"/><text x="861" y="474" text-anchor="middle">Grounded question JSON</text><text x="861" y="488" text-anchor="middle" font-size="9.5" font-weight="600" fill="#64748b">+ cited line range</text>
    <rect x="548" y="508" width="128" height="42" rx="11" fill="#ffffff" stroke="#ead7ae"/><text x="612" y="534" text-anchor="middle">Feedback</text>
    <rect x="688" y="508" width="128" height="42" rx="11" fill="#ffffff" stroke="#ead7ae"/><text x="752" y="534" text-anchor="middle">Live notes</text>
    <rect x="828" y="508" width="134" height="42" rx="11" fill="#ffffff" stroke="#ead7ae"/><text x="895" y="534" text-anchor="middle">Final report</text>
  </g>
  <rect x="548" y="564" width="414" height="50" rx="12" fill="#fff4df" stroke="#ead7ae"/>
  <text x="564" y="586" font-size="12" font-weight="760" fill="#7c4a0b">ranking.json</text>
  <text x="564" y="603" font-size="11" fill="#7c4a0b">fit score → ownership → understanding → candidate ID tie-break</text>

  <!-- protocol -> outputs arrow -->
</svg>""",
}

VISUALS["harness"] = {
    "title": "The harness call sequence",
    "caption": "One interview is start → (suggest → asked → record)* → report, with notes callable between turns. rank is a separate later call on a fresh object using only the job description and final reports.",
    "svg": r"""<svg viewBox="0 0 1000 660" role="img" aria-labelledby="fig-harness-title fig-harness-desc">
  <title id="fig-harness-title">Harness interview sequence diagram</title>
  <desc id="fig-harness-desc">Sequence diagram showing Harness, Copilot, Local LLM, and Candidate interacting across start, a loop of suggest, asked, record, and a final report and later rank call.</desc>
  <defs>
    <marker id="arr-h" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#334155"/>
    </marker>
    <marker id="arr-hi" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#4f46e5"/>
    </marker>
  </defs>
  <!-- actors -->
  <g font-size="13" font-weight="760" text-anchor="middle">
    <rect x="34" y="18" width="192" height="48" rx="12" fill="#172033"/>
    <text x="130" y="48" fill="#ffffff">Harness</text>
    <rect x="266" y="18" width="228" height="48" rx="12" fill="#4338ca"/>
    <text x="380" y="48" fill="#ffffff">Copilot (HumanCopilot)</text>
    <rect x="534" y="18" width="202" height="48" rx="12" fill="#0f766e"/>
    <text x="635" y="48" fill="#ffffff">Local LLM (optional)</text>
    <rect x="776" y="18" width="190" height="48" rx="12" fill="#475569"/>
    <text x="871" y="48" fill="#ffffff">Candidate / Judge</text>
  </g>
  <!-- lifelines -->
  <g stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="5 6">
    <line x1="130" y1="66" x2="130" y2="558"/>
    <line x1="380" y1="66" x2="380" y2="558"/>
    <line x1="635" y1="66" x2="635" y2="538"/>
    <line x1="871" y1="66" x2="871" y2="498"/>
  </g>
  <!-- start -->
  <text x="142" y="94" font-size="11" font-weight="700" fill="#334155">start(resume, repos, job, builds, mode)</text>
  <line x1="130" y1="102" x2="374" y2="102" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-h)"/>
  <line x1="380" y1="128" x2="136" y2="128" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-h)"/>
  <text x="142" y="144" font-size="11" fill="#475569">brief: summary · projects · 4-area plan</text>
  <!-- loop frame -->
  <rect x="22" y="160" width="956" height="330" rx="16" fill="#f8f9ff" stroke="#c7d2fe" stroke-width="1.4" stroke-dasharray="6 5"/>
  <rect x="22" y="160" width="250" height="28" rx="10" fill="#eef0ff" stroke="#c7d2fe"/>
  <text x="36" y="179" font-size="11" font-weight="800" fill="#3730a3">LOOP · up to 10 turns</text>
  <text x="290" y="179" font-size="10.5" fill="#64748b">ai_only: self-stops at 8 or when no new distinct question exists</text>
  <!-- suggest -->
  <text x="142" y="211" font-size="11" font-weight="700" fill="#334155">suggest()</text>
  <line x1="130" y1="218" x2="374" y2="218" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-h)"/>
  <text x="395" y="211" font-size="10.5" font-weight="700" fill="#0f766e">if needed · ≤ 14 s</text>
  <line x1="386" y1="238" x2="629" y2="238" stroke="#4f46e5" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-hi)"/>
  <text x="396" y="231" font-size="10.5" fill="#4338ca">prompt: system + JSON user payload</text>
  <line x1="635" y1="260" x2="392" y2="260" stroke="#4f46e5" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-hi)"/>
  <text x="464" y="254" font-size="10.5" fill="#4338ca">raw text → parse + validate (+ dedupe)</text>
  <line x1="380" y1="286" x2="136" y2="286" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-h)"/>
  <text x="142" y="302" font-size="11" fill="#475569">{question, reason, area, evidence, project} or question = null</text>
  <!-- asked -->
  <text x="142" y="330" font-size="11" font-weight="700" fill="#334155">asked(actual_question) → {}</text>
  <line x1="130" y1="337" x2="374" y2="337" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-h)"/>
  <!-- ask candidate -->
  <line x1="130" y1="362" x2="865" y2="362" stroke="#64748b" stroke-width="1.6" stroke-dasharray="2 4" marker-end="url(#arr-h)"/>
  <text x="514" y="355" font-size="10.5" fill="#475569">interviewer / harness asks the question</text>
  <line x1="871" y1="386" x2="136" y2="386" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-h)"/>
  <text x="510" y="380" font-size="10.5" fill="#475569">candidate answer</text>
  <!-- record -->
  <text x="142" y="415" font-size="11" font-weight="700" fill="#334155">record(answer)</text>
  <line x1="130" y1="422" x2="374" y2="422" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-h)"/>
  <line x1="380" y1="444" x2="136" y2="444" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-h)"/>
  <text x="142" y="460" font-size="11" fill="#475569">{assessment, follow_up, evidence?} · narrow check only if checkable &amp; matched</text>
  <!-- notes -->
  <rect x="310" y="470" width="640" height="1" fill="none"/>
  <text x="500" y="482" text-anchor="middle" font-size="10.5" font-style="italic" fill="#64748b">notes() may be called by the harness between turns → verified / contradicted / unclear</text>
  <!-- report -->
  <text x="142" y="520" font-size="11" font-weight="700" fill="#334155">report()</text>
  <line x1="130" y1="527" x2="374" y2="527" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-h)"/>
  <line x1="380" y1="548" x2="136" y2="548" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-h)"/>
  <text x="142" y="564" font-size="11" fill="#475569">inconclusive report with answer + code + job evidence</text>
  <!-- rank -->
  <rect x="70" y="588" width="860" height="52" rx="14" fill="#fff4df" stroke="#ead7ae" stroke-width="1.3"/>
  <text x="500" y="610" text-anchor="middle" font-size="12" font-weight="760" fill="#7c4a0b">Later, on a fresh object / process: rank(job_description, reports)</text>
  <text x="500" y="628" text-anchor="middle" font-size="11" fill="#92400e">no interview state carried over → deterministic ordered ranking with reasons</text>
</svg>""",
}

VISUALS["suggest"] = {
    "title": "The suggest() decision flow",
    "caption": "A deterministic coverage plan chooses the repo, excerpt, and area. Mode policy then decides whether a draft is checkable (bypassing the LLM), model-drafted through a 14-second guard, or produced by a template fallback.",
    "svg": r"""<svg viewBox="0 0 1000 952" role="img" aria-labelledby="fig-suggest-title fig-suggest-desc">
  <title id="fig-suggest-title">Flowchart of the suggest method</title>
  <desc id="fig-suggest-desc">Flowchart showing early null exits, coverage planning, copilot and ai-only adjustments, deterministic checkable questions, model draft with timeout and validation, fallback templates, and final cached suggestion.</desc>
  <defs>
    <marker id="arr-sg" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
    <marker id="arr-sg-a" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#b45309"/>
    </marker>
  </defs>
  <!-- start -->
  <rect x="350" y="14" width="300" height="44" rx="12" fill="#172033"/>
  <text x="500" y="41" text-anchor="middle" font-size="14" font-weight="760" fill="#ffffff">Harness calls suggest()</text>
  <path d="M500 58 V78" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <!-- D1 -->
  <rect x="330" y="82" width="340" height="52" rx="13" fill="#fff4df" stroke="#d97706" stroke-width="1.5"/>
  <text x="500" y="113" text-anchor="middle" font-size="13" font-weight="700" fill="#7c4a0b">Pending suggestion already cached?</text>
  <path d="M670 108 H704" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="680" y="101" font-size="10.5" font-weight="700" fill="#64748b">yes</text>
  <rect x="708" y="84" width="270" height="48" rx="13" fill="#e6f6f5" stroke="#99d5d2" stroke-width="1.4"/>
  <text x="843" y="113" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f5f61">Return a copy of cached suggestion</text>
  <path d="M500 134 V150" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="510" y="147" font-size="10.5" font-weight="700" fill="#64748b">no</text>
  <!-- D2 D3 D4 -->
  <rect x="330" y="154" width="340" height="52" rx="13" fill="#fff4df" stroke="#d97706" stroke-width="1.5"/>
  <text x="500" y="185" text-anchor="middle" font-size="13" font-weight="700" fill="#7c4a0b">≥ 10 turns, or no repositories?</text>
  <path d="M670 180 H688 V218 H704" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="680" y="174" font-size="10.5" font-weight="700" fill="#64748b">yes</text>
  <path d="M500 206 V222" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="510" y="219" font-size="10.5" font-weight="700" fill="#64748b">no</text>
  <rect x="330" y="226" width="340" height="52" rx="13" fill="#fff4df" stroke="#d97706" stroke-width="1.5"/>
  <text x="500" y="257" text-anchor="middle" font-size="13" font-weight="700" fill="#7c4a0b">Any repository with indexed code?</text>
  <path d="M670 252 H704" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="680" y="246" font-size="10.5" font-weight="700" fill="#64748b">no</text>
  <path d="M500 278 V294" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="510" y="291" font-size="10.5" font-weight="700" fill="#64748b">yes</text>
  <rect x="330" y="298" width="340" height="52" rx="13" fill="#fff4df" stroke="#d97706" stroke-width="1.5"/>
  <text x="500" y="329" text-anchor="middle" font-size="13" font-weight="700" fill="#7c4a0b">ai_only and ≥ 8 turns?</text>
  <path d="M670 324 H688 V316 H704" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="680" y="318" font-size="10.5" font-weight="700" fill="#64748b">yes</text>
  <path d="M500 350 V370" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="510" y="365" font-size="10.5" font-weight="700" fill="#64748b">no</text>
  <!-- null box -->
  <rect x="708" y="190" width="270" height="146" rx="15" fill="#fff1f2" stroke="#fda4af" stroke-width="1.4"/>
  <text x="843" y="219" text-anchor="middle" font-size="13.5" font-weight="760" fill="#9f1239">Return question = null</text>
  <text x="843" y="240" text-anchor="middle" font-size="12" font-weight="600" fill="#9f1239">with a short reason</text>
  <text x="843" y="266" text-anchor="middle" font-size="10.5" fill="#be4560">no repos / 10-turn cap / 8-turn AI cap</text>
  <text x="843" y="284" text-anchor="middle" font-size="10.5" fill="#be4560">no eligible code / repeated question in ai_only</text>
  <text x="843" y="310" text-anchor="middle" font-size="10.5" font-style="italic" fill="#be4560">The interview can then end safely.</text>
  <!-- plan -->
  <rect x="286" y="374" width="428" height="62" rx="14" fill="#eef0ff" stroke="#a5b4fc" stroke-width="1.5"/>
  <text x="500" y="399" text-anchor="middle" font-size="13.5" font-weight="760" fill="#3730a3">Coverage plan: pick repo, excerpt, area</text>
  <text x="500" y="420" text-anchor="middle" font-size="11" fill="#4f46e5">areas rotate ownership → understanding → design_reasoning → job_fit</text>
  <path d="M500 436 V452" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <!-- adjust -->
  <rect x="220" y="456" width="560" height="70" rx="14" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="500" y="479" text-anchor="middle" font-size="13" font-weight="760" fill="#172033">Apply mode-specific adjustment</text>
  <text x="500" y="498" text-anchor="middle" font-size="10.8" fill="#475569">copilot: every second turn reuses last excerpt + Q&amp;A context (if matched &amp; non-empty)</text>
  <text x="500" y="514" text-anchor="middle" font-size="10.8" fill="#475569">ai_only: checkable excerpts first · job_fit searches requirement matches · no answer text used</text>
  <path d="M500 526 V544" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <!-- D6 -->
  <rect x="300" y="548" width="400" height="56" rx="13" fill="#fff4df" stroke="#d97706" stroke-width="1.5"/>
  <text x="500" y="572" text-anchor="middle" font-size="13" font-weight="700" fill="#7c4a0b">ai_only AND behavior(item) exists?</text>
  <text x="500" y="590" text-anchor="middle" font-size="10.5" fill="#92400e">a narrow, checkable operation was detected in the excerpt</text>
  <path d="M300 576 H150 V642" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="236" y="568" font-size="10.5" font-weight="700" fill="#0f766e">yes</text>
  <path d="M700 576 H684 V642" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="710" y="568" font-size="10.5" font-weight="700" fill="#64748b">no</text>
  <!-- deterministic -->
  <rect x="32" y="646" width="238" height="66" rx="14" fill="#e6f6f5" stroke="#99d5d2" stroke-width="1.5"/>
  <text x="151" y="673" text-anchor="middle" font-size="13" font-weight="760" fill="#0f5f61">Deterministic factual question</text>
  <text x="151" y="693" text-anchor="middle" font-size="10.8" fill="#0f766e">generated from behavior(item) — no LLM</text>
  <!-- llm -->
  <rect x="560" y="646" width="250" height="66" rx="14" fill="#eef0ff" stroke="#a5b4fc" stroke-width="1.5"/>
  <text x="685" y="673" text-anchor="middle" font-size="13" font-weight="760" fill="#3730a3">LLM draft via TimedGenerator</text>
  <text x="685" y="693" text-anchor="middle" font-size="10.8" fill="#4f46e5">if configured · 14 s budget · 128 new tokens</text>
  <path d="M685 712 V732" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <!-- D7 -->
  <rect x="548" y="736" width="274" height="62" rx="13" fill="#fff4df" stroke="#d97706" stroke-width="1.5"/>
  <text x="685" y="762" text-anchor="middle" font-size="12.5" font-weight="700" fill="#7c4a0b">Valid JSON · fields · evidence_id</text>
  <text x="685" y="781" text-anchor="middle" font-size="12.5" font-weight="700" fill="#7c4a0b">· no repeat?</text>
  <path d="M822 767 H828" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <text x="820" y="754" font-size="10.5" font-weight="700" fill="#64748b">no</text>
  <rect x="832" y="732" width="150" height="72" rx="13" fill="#fff4df" stroke="#d97706" stroke-width="1.4" stroke-dasharray="5 4"/>
  <text x="907" y="754" text-anchor="middle" font-size="12" font-weight="760" fill="#7c4a0b">Template fallback</text>
  <text x="907" y="771" text-anchor="middle" font-size="10.5" fill="#92400e">on invalid JSON / timeout</text>
  <text x="907" y="787" text-anchor="middle" font-size="10.5" fill="#92400e">reason says what happened</text>
  <text x="690" y="816" font-size="10.5" font-weight="700" fill="#64748b">yes (or no model configured)</text>
  <path d="M685 798 V822" stroke="#64748b" stroke-width="2" fill="none"/>
  <path d="M151 712 V822" stroke="#64748b" stroke-width="2" fill="none"/>
  <path d="M907 804 V822" stroke="#64748b" stroke-width="2" fill="none"/>
  <path d="M151 822 H907" stroke="#64748b" stroke-width="2" fill="none"/>
  <path d="M500 822 V842" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-sg)"/>
  <!-- final -->
  <rect x="300" y="846" width="400" height="64" rx="14" fill="#172033"/>
  <text x="500" y="872" text-anchor="middle" font-size="13.5" font-weight="760" fill="#ffffff">Cache + return the suggestion</text>
  <text x="500" y="894" text-anchor="middle" font-size="11" fill="#cbd5e1">question · reason · area · evidence[code ref] · project?</text>
  <text x="500" y="934" text-anchor="middle" font-size="10.5" fill="#64748b">Note: in ai_only, if the final question duplicates an earlier turn, suggest() returns question = null instead.</text>
</svg>""",
}

VISUALS["lora"] = {
    "title": "LoRA: freeze the base, learn a small low-rank update",
    "caption": "The frozen weight W still processes the input. In parallel, two small trainable matrices A and B learn a low-rank correction, scaled by alpha/r. Only A and B receive gradients and AdamW state.",
    "svg": r"""<svg viewBox="0 0 1000 510" role="img" aria-labelledby="fig-lora-title fig-lora-desc">
  <title id="fig-lora-title">LoRA low-rank adaptation diagram</title>
  <desc id="fig-lora-desc">Input x feeds frozen weight W and a trainable low-rank branch A then B. The branch is scaled by alpha over r and added to the frozen output. Concrete shapes and trainable parameter counts are shown.</desc>
  <defs>
    <marker id="arr-lo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
    <marker id="arr-lo-i" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#4f46e5"/>
    </marker>
  </defs>
  <!-- lane labels -->
  <text x="24" y="30" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#64748b">FROZEN BASE PATH</text>
  <text x="190" y="238" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#4338ca">TRAINABLE LOW-RANK PATH</text>
  <!-- input -->
  <rect x="24" y="110" width="116" height="84" rx="14" fill="#fbfaf7" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="82" y="145" text-anchor="middle" font-size="14" font-weight="760" fill="#172033">input x</text>
  <text x="82" y="167" text-anchor="middle" font-size="11.5" fill="#64748b">k = 1024</text>
  <!-- W -->
  <rect x="190" y="66" width="238" height="108" rx="14" fill="#eef2f7" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="206" y="95" font-size="13.5" font-weight="760" fill="#172033">W · frozen base weight</text>
  <text x="206" y="117" font-size="11.5" fill="#475569">q_proj: 2048 × 1024</text>
  <text x="206" y="136" font-size="11.5" fill="#475569">v_proj: 1024 × 1024</text>
  <text x="206" y="157" font-size="11" font-weight="700" fill="#64748b">no gradients · no optimizer state</text>
  <path d="M140 140 H184" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-lo)"/>
  <!-- branch to A -->
  <path d="M82 194 V306 H184" stroke="#4f46e5" stroke-width="2" fill="none" marker-end="url(#arr-lo-i)"/>
  <text x="92" y="256" font-size="10.5" fill="#4338ca">same x</text>
  <!-- A -->
  <rect x="190" y="264" width="214" height="84" rx="14" fill="#eef0ff" stroke="#a5b4fc" stroke-width="1.5"/>
  <text x="297" y="296" text-anchor="middle" font-size="13.5" font-weight="760" fill="#3730a3">lora_A · trainable</text>
  <text x="297" y="319" text-anchor="middle" font-size="11.5" fill="#4f46e5">r × k = 8 × 1024</text>
  <path d="M404 306 H432" stroke="#4f46e5" stroke-width="2" fill="none" marker-end="url(#arr-lo-i)"/>
  <!-- B -->
  <rect x="438" y="264" width="224" height="84" rx="14" fill="#eef0ff" stroke="#a5b4fc" stroke-width="1.5"/>
  <text x="550" y="296" text-anchor="middle" font-size="13.5" font-weight="760" fill="#3730a3">lora_B · trainable</text>
  <text x="550" y="319" text-anchor="middle" font-size="11.5" fill="#4f46e5">d × r = (q 2048 · v 1024) × 8</text>
  <path d="M662 306 H690" stroke="#4f46e5" stroke-width="2" fill="none" marker-end="url(#arr-lo-i)"/>
  <!-- scale -->
  <rect x="696" y="270" width="128" height="72" rx="14" fill="#fff4df" stroke="#f0c36a" stroke-width="1.5"/>
  <text x="760" y="299" text-anchor="middle" font-size="13" font-weight="760" fill="#7c4a0b">scale α / r</text>
  <text x="760" y="322" text-anchor="middle" font-size="11.5" fill="#92400e">16 / 8 = 2.0</text>
  <!-- add -->
  <circle cx="760" cy="156" r="24" fill="#ffffff" stroke="#172033" stroke-width="2.4"/>
  <text x="760" y="165" text-anchor="middle" font-size="27" font-weight="600" fill="#172033">+</text>
  <path d="M428 118 H640 V156 H732" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-lo)"/>
  <path d="M760 270 V184" stroke="#4f46e5" stroke-width="2" fill="none" marker-end="url(#arr-lo-i)"/>
  <!-- output -->
  <path d="M784 156 H834" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-lo)"/>
  <rect x="840" y="100" width="144" height="112" rx="14" fill="#e6f6f5" stroke="#99d5d2" stroke-width="1.5"/>
  <text x="912" y="132" text-anchor="middle" font-size="14" font-weight="760" fill="#0f5f61">output y</text>
  <text x="912" y="154" text-anchor="middle" font-size="12" fill="#0f766e">= W x +</text>
  <text x="912" y="174" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">(α / r) · B(A x)</text>
  <text x="912" y="195" text-anchor="middle" font-size="10" fill="#0f766e">frozen + small update</text>
  <!-- cards -->
  <rect x="24" y="390" width="296" height="100" rx="14" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="42" y="417" font-size="12.5" font-weight="760" fill="#172033">Trainable parameters</text>
  <text x="42" y="451" font-size="23" font-weight="800" fill="#4338ca">1,146,880</text>
  <text x="42" y="474" font-size="11" fill="#64748b">≈ 0.19% of the 0.6B base model</text>
  <rect x="336" y="390" width="316" height="100" rx="14" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="354" y="417" font-size="12.5" font-weight="760" fill="#172033">Why LoRA fits CPU + notebooks</text>
  <text x="354" y="440" font-size="11.2" fill="#475569">• only A and B get gradients + AdamW state</text>
  <text x="354" y="459" font-size="11.2" fill="#475569">• adapter: 112 tensors · 4.6 MB on disk</text>
  <text x="354" y="478" font-size="11.2" fill="#475569">• base weights stay frozen and portable</text>
  <rect x="668" y="390" width="308" height="100" rx="14" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="686" y="417" font-size="12.5" font-weight="760" fill="#172033">Where LoRA is applied</text>
  <text x="686" y="440" font-size="11.2" fill="#475569">• q_proj and v_proj in all 28 layers</text>
  <text x="686" y="459" font-size="11.2" fill="#475569">• lora_dropout = 0.0 · bias = none</text>
  <text x="686" y="478" font-size="11.2" fill="#475569">• r = 8 · lora_alpha = 16 (scale 2.0)</text>
</svg>""",
}

VISUALS["training"] = {
    "title": "From JSONL to a saved LoRA adapter",
    "caption": "Each training row becomes a single-excerpt runtime-style prompt (only the target excerpt at evidence_id 0) plus a JSON target. Prompt tokens are masked with -100 so loss is computed only on assistant target tokens. The adapter is then evaluated on the 32 held-out rows.",
    "svg": r"""<svg viewBox="0 0 1000 458" role="img" aria-labelledby="fig-train-title fig-train-desc">
  <title id="fig-train-title">Training pipeline diagram</title>
  <desc id="fig-train-desc">Dataset, encode with prompt masking, LoRA training for 192 steps, save adapter artifacts, and validation loss before and after training.</desc>
  <defs>
    <marker id="arr-tr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
  </defs>
  <!-- card 1 -->
  <rect x="22" y="24" width="214" height="172" rx="16" fill="#ffffff" stroke="#99d5d2" stroke-width="1.5"/>
  <rect x="22" y="24" width="214" height="7" rx="3.5" fill="#0f8b8d"/>
  <circle cx="46" cy="56" r="13" fill="#e6f6f5"/><text x="46" y="60" text-anchor="middle" font-size="11.5" font-weight="800" fill="#0f766e">1</text>
  <text x="66" y="61" font-size="14.5" font-weight="760" fill="#172033">Dataset</text>
  <text x="36" y="90" font-size="11.2" fill="#475569"><tspan x="36" dy="0">96 train · 32 held-out validation</tspan><tspan x="36" dy="18">train: 24 per area · val: 8 per area</tspan><tspan x="36" dy="18">Python 48 · JS 24 · Go 24 (train)</tspan><tspan x="36" dy="18">Python 16 · JS 8 · Go 8 (val)</tspan><tspan x="36" dy="20" font-size="10.5" fill="#64748b">single-excerpt target · id 0</tspan></text>
  <!-- arrow -->
  <path d="M236 108 H250" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-tr)"/>
  <!-- card 2 -->
  <rect x="254" y="24" width="214" height="172" rx="16" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.5"/>
  <rect x="254" y="24" width="214" height="7" rx="3.5" fill="#4f46e5"/>
  <circle cx="278" cy="56" r="13" fill="#eef0ff"/><text x="278" y="60" text-anchor="middle" font-size="11.5" font-weight="800" fill="#4338ca">2</text>
  <text x="298" y="61" font-size="14.5" font-weight="760" fill="#172033">Encode</text>
  <text x="268" y="90" font-size="11.2" fill="#475569"><tspan x="268" dy="0">capture single-excerpt prompt</tspan><tspan x="268" dy="18">target: question + reason + id 0</tspan><tspan x="268" dy="18">chat template: prompt + assistant</tspan><tspan x="268" dy="18">labels: -100 on prompt tokens</tspan><tspan x="268" dy="20" font-size="10.5" fill="#64748b">max row 469 tokens · guard prefix</tspan></text>
  <!-- arrow -->
  <path d="M468 108 H482" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-tr)"/>
  <!-- card 3 -->
  <rect x="486" y="24" width="214" height="172" rx="16" fill="#ffffff" stroke="#f0c36a" stroke-width="1.5"/>
  <rect x="486" y="24" width="214" height="7" rx="3.5" fill="#b45309"/>
  <circle cx="510" cy="56" r="13" fill="#fff4df"/><text x="510" y="60" text-anchor="middle" font-size="11.5" font-weight="800" fill="#92400e">3</text>
  <text x="530" y="61" font-size="14.5" font-weight="760" fill="#172033">Train LoRA</text>
  <text x="500" y="90" font-size="11.2" fill="#475569"><tspan x="500" dy="0">per-example forward (batch 1)</tspan><tspan x="500" dy="18">causal LM cross-entropy loss</tspan><tspan x="500" dy="18">backward → clip 1.0 → AdamW</tspan><tspan x="500" dy="18">lr 2e-4 · seed 42 · float32</tspan><tspan x="500" dy="20" font-size="10.5" fill="#92400e">2 epochs × 96 = 192 steps</tspan></text>
  <!-- arrow -->
  <path d="M700 108 H714" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arr-tr)"/>
  <!-- card 4 -->
  <rect x="718" y="24" width="260" height="172" rx="16" fill="#ffffff" stroke="#99d5d2" stroke-width="1.5"/>
  <rect x="718" y="24" width="260" height="7" rx="3.5" fill="#0f8b8d"/>
  <circle cx="742" cy="56" r="13" fill="#e6f6f5"/><text x="742" y="60" text-anchor="middle" font-size="11.5" font-weight="800" fill="#0f766e">4</text>
  <text x="762" y="61" font-size="14.5" font-weight="760" fill="#172033">Save artifacts</text>
  <text x="734" y="90" font-size="11.2" fill="#475569"><tspan x="734" dy="0">adapter_config.json · r=8, alpha=16</tspan><tspan x="734" dy="18">adapter_model.safetensors</tspan><tspan x="734" dy="18">training_metrics.json</tspan><tspan x="734" dy="18">112 tensors · 1,146,880 params</tspan><tspan x="734" dy="20" font-size="10.5" fill="#64748b">weights file: 4,602,248 bytes</tspan></text>
  <!-- validation before -->
  <path d="M100 196 V246" stroke="#4f46e5" stroke-width="1.7" stroke-dasharray="5 4" fill="none" marker-end="url(#arr-tr)"/>
  <text x="108" y="224" font-size="10.5" fill="#4338ca">validation split (unseen)</text>
  <rect x="22" y="250" width="270" height="94" rx="14" fill="#eef0ff" stroke="#c7d2fe" stroke-width="1.5"/>
  <text x="38" y="276" font-size="10.5" font-weight="800" letter-spacing="0.8" fill="#4338ca">BEFORE TRAINING · VALIDATION</text>
  <text x="38" y="313" font-size="26" font-weight="800" fill="#3730a3">3.4643</text>
  <text x="38" y="332" font-size="11" fill="#4f46e5">32 held-out examples · CPU float32</text>
  <!-- validation after -->
  <path d="M560 196 V246" stroke="#0f766e" stroke-width="1.7" stroke-dasharray="5 4" fill="none" marker-end="url(#arr-tr)"/>
  <text x="568" y="224" font-size="10.5" fill="#0f766e">evaluate after training</text>
  <rect x="330" y="250" width="280" height="94" rx="14" fill="#e6f6f5" stroke="#99d5d2" stroke-width="1.5"/>
  <text x="346" y="276" font-size="10.5" font-weight="800" letter-spacing="0.8" fill="#0f766e">AFTER 2 EPOCHS · VALIDATION</text>
  <text x="346" y="313" font-size="26" font-weight="800" fill="#0f5f61">1.1430</text>
  <text x="346" y="332" font-size="11" fill="#0f766e">from 3.4643 · ≈ 67% lower on this set</text>
  <!-- note -->
  <rect x="640" y="246" width="338" height="102" rx="14" fill="#fff4df" stroke="#f0d49b" stroke-width="1.5"/>
  <text x="656" y="272" font-size="12.5" font-weight="760" fill="#7c4a0b">What validation loss measures</text>
  <text x="656" y="294" font-size="11.2" fill="#92400e">• cross-entropy on assistant target tokens only</text>
  <text x="656" y="313" font-size="11.2" fill="#92400e">• lower = better target prediction on this set</text>
  <text x="656" y="333" font-size="11.2" font-weight="700" fill="#7c4a0b">• NOT a measure of question quality or truth</text>
  <!-- formula strip -->
  <rect x="22" y="370" width="956" height="66" rx="14" fill="#f8fafc" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="42" y="398" font-size="13" font-weight="700" fill="#172033" font-family="ui-monospace, SFMono-Regular, Consolas, monospace">labels = [-100] * len(prompt_ids) + target_ids</text>
  <text x="42" y="421" font-size="11.5" fill="#475569">Prompt tokens contribute no loss; only the assistant JSON target tokens are supervised. Validation loss is measured in <tspan font-style="italic">eval()</tspan> mode with no gradients.</text>
</svg>""",
}

VISUALS["evaluation"] = {
    "title": "Evaluation: schema validity, grounding, and excerpt selection",
    "caption": "All 32 held-out rows run in single-excerpt mode (only the target excerpt at evidence_id 0) through both the base model and the base plus adapter. Schema validity checks JSON structure; raw grounding checks whether the question names a symbol or behavior keyword from the cited excerpt; guard fallback reports whether the runtime guard replaced the draft; latency is per-draft CPU wall time versus the 14 s budget. Base scores 32/32 schema, 29/32 grounded, 1/32 fallback, p50 23.92 s; adapted scores 32/32 schema, 32/32 grounded, 0/32 fallback, p50 15.47 s. Both exceed the 14 s budget.",
    "svg": r"""<svg viewBox="0 0 1000 664" role="img" aria-labelledby="fig-eval-title fig-eval-desc">
  <title id="fig-eval-title">Base versus adapted evaluation results</title>
  <desc id="fig-eval-desc">Single-excerpt evaluation pipeline and result bars. Schema pass is 32 of 32 for both versions. Raw grounding is 29 of 32 for base and 32 of 32 for adapted. Evidence id 0 is 32 of 32 for both by construction. Guard fallback is 1 of 32 for base and 0 of 32 for adapted. CPU latency p50 is 23.92 seconds for base and 15.47 seconds for adapted, both above the 14 second budget.</desc>
  <defs>
    <marker id="arr-ev" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
  </defs>
  <!-- source -->
  <rect x="20" y="44" width="178" height="82" rx="14" fill="#fbfaf7" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="109" y="72" text-anchor="middle" font-size="14" font-weight="760" fill="#172033">32 held-out rows</text>
  <text x="109" y="92" text-anchor="middle" font-size="11.2" fill="#475569">4 areas · 3 languages</text>
  <text x="109" y="110" text-anchor="middle" font-size="10.5" fill="#64748b">target excerpt only · never trained</text>
  <!-- versions -->
  <path d="M198 74 H218 V51 H240" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-ev)"/>
  <path d="M198 96 H218 V135 H240" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-ev)"/>
  <rect x="244" y="18" width="206" height="66" rx="13" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="258" y="45" font-size="13.5" font-weight="760" fill="#172033">Base Qwen3-0.6B</text>
  <text x="258" y="63" font-size="11" fill="#64748b">no adapter</text>
  <rect x="244" y="102" width="206" height="66" rx="13" fill="#eef0ff" stroke="#a5b4fc" stroke-width="1.4"/>
  <text x="258" y="129" font-size="13.5" font-weight="760" fill="#3730a3">Base + LoRA adapter</text>
  <text x="258" y="147" font-size="11" fill="#4f46e5">r=8 · q_proj / v_proj</text>
  <path d="M450 51 H470 V76 H486" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-ev)"/>
  <path d="M450 135 H470 V116 H486" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-ev)"/>
  <!-- prompt -->
  <rect x="490" y="46" width="212" height="96" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="506" y="72" font-size="13" font-weight="760" fill="#172033">Same single-excerpt prompt</text>
  <text x="506" y="93" font-size="11.2" fill="#475569"><tspan x="506" dy="0">suggest_question + LocalLLM</tspan><tspan x="506" dy="16">greedy decode · capture raw text</tspan><tspan x="506" dy="16">record schema, grounding, latency</tspan></text>
  <!-- bracket to checks -->
  <path d="M702 94 H720" stroke="#64748b" stroke-width="1.8" fill="none"/>
  <path d="M720 54 V150" stroke="#64748b" stroke-width="1.8" fill="none"/>
  <path d="M720 54 H738" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-ev)"/>
  <path d="M720 150 H738" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-ev)"/>
  <!-- checks -->
  <rect x="742" y="18" width="238" height="72" rx="13" fill="#e6f6f5" stroke="#99d5d2" stroke-width="1.4"/>
  <text x="756" y="44" font-size="12.5" font-weight="760" fill="#0f5f61">1 · check_schema(raw)</text>
  <text x="756" y="63" font-size="10.8" fill="#0f766e">parse JSON object/fence · keys question,</text>
  <text x="756" y="79" font-size="10.8" fill="#0f766e">reason, evidence_id · types + id 0</text>
  <rect x="742" y="108" width="238" height="84" rx="13" fill="#fff4df" stroke="#f0d49b" stroke-width="1.4"/>
  <text x="756" y="134" font-size="12.5" font-weight="760" fill="#7c4a0b">2 · grounding + guard + latency</text>
  <text x="756" y="153" font-size="10.8" fill="#92400e">raw question ∩ CITED excerpt terms</text>
  <text x="756" y="169" font-size="10.8" fill="#92400e">evidence_id == 0 (single source)</text>
  <text x="756" y="185" font-size="10.8" fill="#92400e">guard fallback + CPU time vs 14 s</text>
  <text x="500" y="224" text-anchor="middle" font-size="11" fill="#64748b">→ 64 records (32 base + 32 adapted) + summary saved to lora_eval.json</text>
  <!-- results panel -->
  <rect x="20" y="242" width="960" height="400" rx="18" fill="#ffffff" stroke="#d9d6ce" stroke-width="1.5"/>
  <text x="44" y="276" font-size="16" font-weight="780" fill="#172033">Results at a glance</text>
  <text x="44" y="295" font-size="11.5" fill="#64748b">Grounding = raw question references an actual symbol or behavior keyword from the cited excerpt (single-excerpt mode).</text>
  <!-- schema group -->
  <text x="44" y="336" font-size="13" font-weight="760" fill="#172033">JSON schema pass rate</text>
  <text x="44" y="368" font-size="11.5" font-weight="700" fill="#475569">Base</text>
  <rect x="112" y="350" width="250" height="24" rx="8" fill="#eef2f7"/>
  <rect x="112" y="350" width="250" height="24" rx="8" fill="#94a3b8"/>
  <text x="374" y="367" font-size="12" font-weight="760" fill="#172033">32/32 · 100%</text>
  <text x="44" y="410" font-size="11.5" font-weight="700" fill="#4338ca">Adapted</text>
  <rect x="112" y="392" width="250" height="24" rx="8" fill="#eef2f7"/>
  <rect x="112" y="392" width="250" height="24" rx="8" fill="#4f46e5"/>
  <text x="374" y="409" font-size="12" font-weight="760" fill="#172033">32/32 · 100%</text>
  <text x="44" y="446" font-size="11" fill="#64748b">Both versions already follow the JSON contract.</text>
  <line x1="502" y1="320" x2="502" y2="462" stroke="#e5e2da" stroke-width="1.4"/>
  <!-- grounding group -->
  <text x="524" y="336" font-size="13" font-weight="760" fill="#172033">Raw grounding rate</text>
  <text x="524" y="368" font-size="11.5" font-weight="700" fill="#475569">Base</text>
  <rect x="592" y="350" width="280" height="24" rx="8" fill="#eef2f7"/>
  <rect x="592" y="350" width="253.75" height="24" rx="8" fill="#94a3b8"/>
  <text x="884" y="367" font-size="12" font-weight="760" fill="#172033">29/32 · 90.6%</text>
  <text x="524" y="410" font-size="11.5" font-weight="700" fill="#0f766e">Adapted</text>
  <rect x="592" y="392" width="280" height="24" rx="8" fill="#eef2f7"/>
  <rect x="592" y="392" width="280" height="24" rx="8" fill="#0f8b8d"/>
  <text x="884" y="409" font-size="12" font-weight="760" fill="#172033">32/32 · 100%</text>
  <text x="524" y="446" font-size="11.5" font-weight="760" fill="#0f766e">Adapted: +3 examples (29 → 32) on 32 rows</text>
  <!-- secondary metrics -->
  <line x1="44" y1="466" x2="956" y2="466" stroke="#e5e2da" stroke-width="1.2"/>
  <text x="44" y="490" font-size="12.5" font-weight="760" fill="#172033">Evidence_id = 0</text>
  <text x="260" y="490" font-size="12" fill="#475569">Base 32/32 · Adapted 32/32 · trivial with one supplied excerpt</text>
  <text x="44" y="512" font-size="12.5" font-weight="760" fill="#172033">Guard fallback</text>
  <text x="260" y="512" font-size="12" fill="#475569">Base 1/32 (3.1%) · Adapted 0/32 (0.0%) · generic rejections 0/32 both</text>
  <text x="44" y="534" font-size="12.5" font-weight="760" fill="#172033">CPU latency</text>
  <text x="260" y="534" font-size="11.5" fill="#475569">Base p50 23.92 s · p95 34.61 s · max 35.72 s | Adapted p50 15.47 s · p95 17.45 s · max 18.47 s (14 s budget: both over)</text>
  <!-- insight cards -->
  <rect x="44" y="556" width="440" height="66" rx="13" fill="#e6f6f5" stroke="#99d5d2" stroke-width="1.3"/>
  <text x="60" y="580" font-size="12.5" font-weight="760" fill="#0f5f61">What the adapter improved</text>
  <text x="60" y="599" font-size="11.2" fill="#0f766e">Grounding 29 → 32/32, fallback 1 → 0, faster CPU drafts,</text>
  <text x="60" y="614" font-size="11.2" fill="#0f766e">but both versions still exceed the 14 s budget.</text>
  <rect x="504" y="556" width="456" height="66" rx="13" fill="#fff4df" stroke="#f0d49b" stroke-width="1.3"/>
  <text x="520" y="580" font-size="12.5" font-weight="760" fill="#7c4a0b">Why evidence_id is 32/32</text>
  <text x="520" y="599" font-size="11.2" fill="#92400e">Only the target excerpt is supplied (id 0); the earlier</text>
  <text x="520" y="614" font-size="11.2" fill="#92400e">four-excerpt ablation stayed at chance (8/32).</text>
</svg>""",
}

VISUALS["packaging"] = {
    "title": "How the submission notebook is built",
    "caption": "The submission notebook is generated from current source files and adapter bytes, so it never depends on local paths. The development notebook is refreshed separately; the submission notebook is rebuilt from scratch.",
    "svg": r"""<svg viewBox="0 0 1000 500" role="img" aria-labelledby="fig-pack-title fig-pack-desc">
  <title id="fig-pack-title">Submission notebook build pipeline</title>
  <desc id="fig-pack-desc">Source modules and adapter files feed build_cpu_submission.py, which zips and base64-encodes the adapter and embeds modules into an eleven-cell cpu_submission notebook evaluated by the harness. A separate sync script refreshes the development notebook only.</desc>
  <defs>
    <marker id="arr-pk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
    <marker id="arr-pk-i" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#4f46e5"/>
    </marker>
  </defs>
  <!-- source -->
  <rect x="20" y="22" width="224" height="136" rx="16" fill="#fbfaf7" stroke="#d9d6ce" stroke-width="1.4"/>
  <text x="36" y="47" font-size="10.5" font-weight="800" letter-spacing="1.1" fill="#64748b">SOURCE OF TRUTH</text>
  <text x="36" y="73" font-size="15" font-weight="760" fill="#172033">Repository files</text>
  <text x="36" y="98" font-size="11.5" fill="#475569">14 modules + 2 adapter files</text>
  <text x="36" y="118" font-size="11.5" fill="#475569">adapter_model.safetensors · 4.6 MB</text>
  <text x="36" y="138" font-size="11.5" fill="#475569">training_metrics.json stays in repo</text>
  <!-- dev branch -->
  <path d="M132 158 V180" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-pk)"/>
  <rect x="20" y="184" width="224" height="58" rx="13" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="36" y="207" font-size="12.5" font-weight="760" fill="#172033">sync_notebook_modules.py</text>
  <text x="36" y="225" font-size="11" fill="#64748b">refresh MODULES cell only</text>
  <path d="M132 242 V264" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-pk)"/>
  <rect x="20" y="268" width="224" height="70" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="36" y="293" font-size="12.5" font-weight="760" fill="#172033">development_local.ipynb</text>
  <text x="36" y="313" font-size="11" fill="#64748b">Colab experiments · no adapter</text>
  <!-- arrow source -> build -->
  <path d="M244 80 H278" stroke="#4f46e5" stroke-width="2" fill="none" marker-end="url(#arr-pk-i)"/>
  <!-- build -->
  <rect x="282" y="50" width="214" height="86" rx="14" fill="#eef0ff" stroke="#a5b4fc" stroke-width="1.5"/>
  <text x="298" y="77" font-size="13" font-weight="760" fill="#3730a3">build_cpu_submission.py</text>
  <text x="298" y="97" font-size="11.2" fill="#4f46e5">reads current source + adapter</text>
  <text x="298" y="114" font-size="11.2" fill="#4f46e5">zips adapter → base64</text>
  <text x="298" y="131" font-size="11.2" fill="#4f46e5">embeds MODULES dict → cells</text>
  <path d="M389 136 V158" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-pk)"/>
  <rect x="282" y="162" width="214" height="48" rx="12" fill="#fff4df" stroke="#f0d49b" stroke-width="1.4"/>
  <text x="389" y="183" text-anchor="middle" font-size="11.5" font-weight="760" fill="#7c4a0b">zip + base64 ≈ 5.6 MB string</text>
  <text x="389" y="199" text-anchor="middle" font-size="10.5" fill="#92400e">embedded in code cell 7</text>
  <path d="M496 186 H544" stroke="#4f46e5" stroke-width="2" fill="none" marker-end="url(#arr-pk-i)"/>
  <!-- notebook -->
  <rect x="548" y="24" width="432" height="256" rx="16" fill="#f8f9ff" stroke="#c7d2fe" stroke-width="1.6"/>
  <path d="M548 40 Q548 24 564 24 H964 Q980 24 980 40 V62 H548 Z" fill="#4338ca"/>
  <text x="566" y="48" font-size="12.5" font-weight="760" fill="#ffffff">cpu_submission.ipynb · 11 cells · rebuilt from scratch</text>
  <!-- rows -->
  <g font-size="11.2" font-weight="600" fill="#334155">
    <rect x="566" y="74" width="396" height="28" rx="8" fill="#ffffff" stroke="#dbe3ff"/><text x="580" y="92">Setup · pin packages + download pinned Qwen snapshot</text>
    <rect x="566" y="107" width="396" height="28" rx="8" fill="#ffffff" stroke="#dbe3ff"/><text x="580" y="125">Locate starter kit · from harness import run</text>
    <rect x="566" y="140" width="396" height="28" rx="8" fill="#ffffff" stroke="#dbe3ff"/><text x="580" y="158">Embedded MODULES · 14 Python files</text>
    <rect x="566" y="173" width="396" height="28" rx="8" fill="#ffffff" stroke="#dbe3ff"/><text x="580" y="191">Offline load · unzip + base64 adapter · prewarm Copilot</text>
    <rect x="566" y="206" width="396" height="28" rx="8" fill="#fff4df" stroke="#f0d49b"/><text x="580" y="224" fill="#7c4a0b">DEMO = False  ← keep false for evaluation</text>
    <rect x="566" y="239" width="396" height="28" rx="8" fill="#e6f6f5" stroke="#99d5d2"/><text x="580" y="257" fill="#0f5f61">run(Copilot())  ← no arguments in final cell</text>
  </g>
  <!-- eval runtime -->
  <path d="M764 280 V318" stroke="#64748b" stroke-width="1.8" fill="none" marker-end="url(#arr-pk)"/>
  <rect x="548" y="322" width="432" height="84" rx="14" fill="#e6f6f5" stroke="#99d5d2" stroke-width="1.5"/>
  <text x="566" y="348" font-size="13" font-weight="760" fill="#0f5f61">Evaluation environment</text>
  <text x="566" y="369" font-size="11.3" fill="#0f766e">supplies HARNESS_CANDIDATE / SCRIPT / MODE / OUT</text>
  <text x="566" y="388" font-size="11.3" fill="#0f766e">runs notebook first cell → last cell, unmodified</text>
  <!-- verify -->
  <path d="M548 356 H534 V392 H520" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4" fill="none" marker-end="url(#arr-pk)"/>
  <rect x="20" y="356" width="500" height="128" rx="14" fill="#fffaf0" stroke="#f0d49b" stroke-width="1.5"/>
  <text x="40" y="384" font-size="14" font-weight="760" fill="#7c4a0b">Verify before submitting</text>
  <text x="40" y="410" font-size="11.8" fill="#92400e">• 14 embedded modules equal current source</text>
  <text x="40" y="430" font-size="11.8" fill="#92400e">• code cells compile · embedded adapter bytes identical</text>
  <text x="40" y="450" font-size="11.8" fill="#92400e">• DEMO = False · run(Copilot()) present</text>
  <text x="40" y="470" font-size="11.8" fill="#92400e">• seven harness methods intact · 59/59 unit tests pass</text>
</svg>""",
}

