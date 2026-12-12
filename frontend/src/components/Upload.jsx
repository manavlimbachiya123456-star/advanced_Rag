import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { FileText, FolderOpen, UploadCloud } from "lucide-react";
import { API } from "../api";

async function fetchDocuments(signal) {
  const { data } = await axios.get(`${API}/documents`, { signal });
  return data;
}

export default function Upload() {
  const input = useRef(null);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState(null);
  const [documents, setDocuments] = useState(null);
  const [listError, setListError] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetchDocuments(controller.signal)
      .then(setDocuments)
      .catch(() => {
        if (!controller.signal.aborted) setListError(true);
      });
    return () => controller.abort();
  }, []);

  async function uploadFile(event) {
    event.preventDefault();
    if (!file || loading) return;

    const formData = new FormData();
    formData.append("file", file);
    setLoading(true);
    setStatus(null);

    try {
      const { data } = await axios.post(`${API}/upload`, formData);
      setStatus({ text: `PDF indexed · ${data.chunks_added} chunks added` });
      setFile(null);
      input.current.value = "";
      try {
        setDocuments(await fetchDocuments());
        setListError(false);
      } catch {
        setListError(true);
      }
    } catch (error) {
      const detail = error.response?.data?.detail;
      setStatus({ error: true, text: typeof detail === "string" ? detail : "Couldn’t upload the PDF. Try again." });
    } finally {
      setLoading(false);
    }
  }

  return (
    <aside className="library" aria-label="Knowledge base">
      <div className="library-title">
        <FolderOpen size={21} aria-hidden="true" />
        <h2>Knowledge base</h2>
      </div>
      <form onSubmit={uploadFile}>
        <label className="file-picker">
          <input
            ref={input}
            className="sr-only"
            type="file"
            accept=".pdf,application/pdf"
            disabled={loading}
            aria-label="Choose PDF"
            onChange={(event) => {
              setFile(event.target.files[0] ?? null);
              setStatus(null);
            }}
          />
          <UploadCloud size={22} aria-hidden="true" />
          <strong>{file?.name || "Choose a PDF"}</strong>
          <small>PDF · up to 10 MB</small>
        </label>
        <button className="upload-button" type="submit" disabled={loading || !file}>
          {loading ? "Indexing PDF…" : "Upload PDF"}
        </button>
        {status && <p className={`upload-status ${status.error ? "error" : ""}`} role={status.error ? "alert" : "status"}>{status.text}</p>}
      </form>

      <section className="documents" aria-labelledby="documents-title">
        <h3 id="documents-title">Indexed documents {documents && <span>{documents.length}</span>}</h3>
        {listError && <p role="status">Couldn’t load the document list.</p>}
        {!documents && !listError && <p role="status">Loading documents…</p>}
        {documents?.length === 0 && !listError && <p>Uploaded PDFs will appear here.</p>}
        {documents?.length > 0 && (
          <ul>
            {documents.map((doc) => (
              <li key={doc.document_id}>
                <span className="document-icon"><FileText size={17} aria-hidden="true" /></span>
                <div><strong>{doc.filename}</strong><small>{doc.chunks} {doc.chunks === 1 ? "chunk" : "chunks"}</small></div>
              </li>
            ))}
          </ul>
        )}
      </section>
    </aside>
  );
}
