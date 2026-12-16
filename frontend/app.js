"use strict";

// 개발 서버는 /ui/ 에서 화면을 주고 API가 루트에 있다. Caddy 배포는 API가 /api/ 아래에 있다.
const API_URL = location.pathname.startsWith("/ui/") ? "/chat/compare" : "/api/chat/compare";

const TARGET_LABELS = { local: "로컬 (Ollama)", openai: "OpenAI 기준선", openai_upper: "OpenAI 상위" };
const STATUS_LABELS = {
  answered: "인용 검증 통과",
  no_evidence: "근거 없음",
  quote_mismatch: "인용 불일치 · 답변 차단",
  extractive_fallback: "로컬 장애 · 원문 발췌",
  blocked: "클라우드 전송 차단",
  error: "호출 실패",
};

const $ = (id) => document.getElementById(id);

// 모델 답변과 문서 원문은 textContent로만 넣는다(HTML로 해석하지 않는다).
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const seconds = (ms) => `${(ms / 1000).toFixed(1)}초`;

function quotes(citations) {
  return citations.map((citation) => {
    const box = el("div");
    box.append(el("div", citation.section_id, "meta"), el("blockquote", citation.quote));
    return box;
  });
}

function modelCard(result) {
  const card = el("article", null, "card");
  card.append(
    el("h3", TARGET_LABELS[result.target]),
    el("div", result.model, "meta"),
    el("div", STATUS_LABELS[result.status], `badge ${result.status}`),
  );

  const facts = [];
  if (result.latency_ms !== null) facts.push(`응답 ${seconds(result.latency_ms)}`);
  if (result.input_tokens !== null) {
    facts.push(`토큰 입력 ${result.input_tokens} · 출력 ${result.output_tokens}`);
  }
  card.append(el("div", facts.join(" · "), "meta"));

  if (result.status !== "answered") card.append(el("p", result.message));
  if (result.answer) card.append(el("p", result.answer, "answer"));
  if (result.comparison) {
    const list = el("dl");
    for (const [label, value] of [
      ["질문 값", result.comparison.target_value],
      ["기준", result.comparison.standard_range],
      ["모델 판정", result.comparison.judgment],
    ]) {
      list.append(el("dt", label), el("dd", value));
    }
    card.append(list);
  }
  card.append(...quotes(result.citations));
  return card;
}

function sectionCard(title, meta, content, className) {
  const card = el("details", null, `card ${className || ""}`);
  card.append(el("summary", title), el("div", meta, "meta"), el("pre", content));
  return card;
}

function render(data) {
  $("models").replaceChildren(...data.models.map(modelCard));

  const sections = data.sections.map((section) => {
    const card = sectionCard(section.section_id, section.heading_path, section.content);
    card.open = true;
    return card;
  });
  $("sections").replaceChildren(...(sections.length ? [el("h2", "원문 직접 조회"), ...sections] : []));

  const candidates = data.candidates.map((candidate, index) =>
    sectionCard(
      `${index + 1}. ${candidate.section_id} · 점수 ${candidate.score.toFixed(3)}` +
        (candidate.passed ? "" : " · 임계값 미만(전달 안 함)"),
      `${candidate.doc_id} ${candidate.section_code}절 · ${candidate.security_level}`,
      candidate.content,
      candidate.passed ? "" : "excluded",
    ),
  );
  $("candidates").replaceChildren(
    ...(candidates.length ? [el("h2", "검색 후보 (세 모델 공통 순서)"), ...candidates] : []),
  );
}

function errorMessage(status, body) {
  if (body && typeof body.detail === "string") return body.detail;
  if (status === 422) return "질문을 1~500자로 입력해 주세요.";
  return `요청에 실패했습니다 (HTTP ${status}).`;
}

async function ask(event) {
  event.preventDefault();
  const status = $("status");
  const button = $("submit");
  button.disabled = true;
  status.className = "";
  render({ models: [], sections: [], candidates: [] });

  const started = Date.now();
  const tick = () => {
    status.textContent = `처리 중… ${seconds(Date.now() - started)} (첫 요청은 모델을 읽느라 오래 걸립니다)`;
  };
  tick();
  const timer = setInterval(tick, 500);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Role": $("role").value },
      body: JSON.stringify({ question: $("question").value }),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) throw new Error(errorMessage(response.status, data));

    render(data);
    const search = data.retrieval_ms ? ` · 검색 ${seconds(data.retrieval_ms)}` : "";
    status.textContent = `${data.message}${search} · 전체 ${seconds(data.total_ms)}`;
  } catch (error) {
    status.className = "failed";
    status.textContent = error.message;
  } finally {
    clearInterval(timer);
    button.disabled = false;
  }
}

$("ask").addEventListener("submit", ask);
for (const sample of $("samples").querySelectorAll("button")) {
  sample.addEventListener("click", () => {
    $("question").value = sample.textContent;
  });
}
