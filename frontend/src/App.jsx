import { useState } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import { ArrowUp, BookOpen, FileText, List, Search, Sparkles } from "lucide-react";
import Upload from "./components/Upload";
import { API } from "./api";
import "./App.css";

const suggestions = [
  { Icon: List, label: "Summarize", question: "Summarize the key points in my documents." },
  { Icon: Search, label: "Find themes", question: "What are the main themes across my documents?" },
  { Icon: BookOpen, label: "Find examples", question: "What examples do my documents discuss?" },
];

export default function App() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function askQuestion(event) {
    event.preventDefault();
    const submittedQuestion = question.trim();
    if (!submittedQuestion || loading) return;

    setLoading(true);
    setResult(null);
    setError("");
    try {
      const { data } = await axios.post(`${API}/ask`, { question: submittedQuestion });
      setResult(data);
    } catch {
      setError("Couldn’t get an answer. Try submitting your question again.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <header className="topbar">
        <span className="brand-icon"><Sparkles size={20} aria-hidden="true" /></span>
        <span>Advanced RAG</span>
      </header>

      <div className="workspace">
        <Upload />
        <main className="main-panel">
          <div className="content">
            <div className="intro">
              <div className="hero-icon"><Sparkles size={31} aria-hidden="true" /></div>
              <h1>Ask your documents</h1>
              <p>Explore your PDFs and trace answers back to their sources.</p>
            </div>

            <form className="composer" onSubmit={askQuestion}>
              <label className="sr-only" htmlFor="question">Question</label>
              <textarea
                id="question"
                rows={2}
                maxLength={4000}
                placeholder="Ask a question about your documents"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
              />
              <button className="send" type="submit" aria-label="Ask question" disabled={loading || !question.trim()}>
                <ArrowUp size={21} aria-hidden="true" />
              </button>
            </form>

            <div className="suggestions">
              {suggestions.map(({ Icon, label, question: prompt }) => (
                <button key={label} type="button" onClick={() => setQuestion(prompt)}>
                  <Icon size={16} aria-hidden="true" /> {label}
                </button>
              ))}
            </div>

            {loading && <p className="notice" role="status">Searching your documents…</p>}
            {error && <p className="notice error" role="alert">{error}</p>}

            {result && (
              <section className="answer" aria-label="Response" aria-live="polite">
                <div className="answer-heading">
                  <h2>Answer</h2>
                  <span className={`grounding ${result.grounded ? "verified" : ""}`}>
                    {result.grounded ? "Grounding passed" : "Grounding failed"}
                  </span>
                </div>
                <p className="submitted-question">{result.question}</p>
                <div className="markdown"><ReactMarkdown>{result.answer}</ReactMarkdown></div>
                <details className="execution">
                  <summary>Execution details</summary>
                  <dl>
                    <dt>Optimized query</dt><dd>{result.optimized_query}</dd>
                    <dt>Attempts</dt><dd>{result.attempts}</dd>
                  </dl>
                </details>
                <div className="sources">
                  <h3>Sources <span>{result.sources.length}</span></h3>
                  {result.sources.length === 0 && <p>No sources returned.</p>}
                  {result.sources.map((source) => (
                    <details className="source" key={source.id}>
                      <summary>
                        <FileText size={16} aria-hidden="true" />
                        <span>{source.filename || "Untitled source"}</span>
                        {source.page != null && <small>Page {source.page}</small>}
                      </summary>
                      <p>{source.content}</p>
                      {source.rerank_score != null && <small>Rerank score {Number(source.rerank_score).toFixed(3)}</small>}
                    </details>
                  ))}
                </div>
              </section>
            )}
          </div>
        </main>
      </div>
    </>
  );
}
