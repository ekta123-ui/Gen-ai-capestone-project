const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak } = require('docx');

const F = "Arial";
const p = (t, o = {}) => new Paragraph({ spacing: { after: 120, line: 300 }, ...o,
  children: [new TextRun({ text: t, font: F, size: 22, ...(o.run || {}) })] });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const b = t => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 },
  children: [new TextRun({ text: t, font: F, size: 22 })] });
const code = t => new Paragraph({ spacing: { after: 40 }, shading: { type: ShadingType.CLEAR, fill: "F2F2F2" },
  children: [new TextRun({ text: t, font: "Courier New", size: 19 })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, rows) {
  const total = widths.reduce((a, c) => a + c, 0);
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({ children: r.map((c, ci) => new TableCell({
      width: { size: widths[ci], type: WidthType.DXA }, borders,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "DCE6F1" } : undefined,
      children: [new Paragraph({ children: [new TextRun({ text: c, font: F, size: 20, bold: ri === 0 })] })] })) })) });
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: F, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: F, size: 32, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: F, size: 26, bold: true, color: "2F5496" },
        paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ] },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    children: [
      new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "DocuMind", font: F, size: 64, bold: true, color: "1F3864" })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
        children: [new TextRun({ text: "A Retrieval-Augmented Generation Assistant for Document Question Answering", font: F, size: 30 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 800 },
        children: [new TextRun({ text: "Generative AI \u2013 Capstone Project (Streamlit)", font: F, size: 26, italics: true })] }),
      p("Name: [Your Name]", { alignment: AlignmentType.CENTER }),
      p("Roll No. / Course: [Your Roll No.] / [Course Name]", { alignment: AlignmentType.CENTER }),
      p("Submitted to: [Instructor Name]", { alignment: AlignmentType.CENTER }),
      p("Date: November 2026", { alignment: AlignmentType.CENTER }),
      new Paragraph({ children: [new PageBreak()] }),

      h1("1. Abstract"),
      p("Large language models write fluent text but can state facts that are not true, and they know nothing about a user\u2019s private files. This project builds DocuMind, a Streamlit web application that answers questions about uploaded documents using Retrieval-Augmented Generation (RAG). Documents are split into overlapping chunks and indexed with TF-IDF. For each question the most relevant passages are retrieved and passed to a language model (Claude), which is instructed to answer only from that context and to cite its sources. When no API key is available the app falls back to an extractive answerer, so it always runs. A retrieval evaluation on a small bundled question set and an automated test suite are included."),

      h1("2. Introduction and Problem Statement"),
      p("Students and professionals regularly need answers from long documents such as notes, papers and reports. Searching by keyword is slow, and asking a general-purpose chatbot risks hallucinated answers with no way to verify them. The goal of this capstone is a small, understandable system that gives grounded, cited answers from a user\u2019s own files."),
      h2("2.1 Objectives"),
      b("Accept .txt, .md and .pdf documents through a web interface."),
      b("Retrieve the passages most relevant to a natural-language question."),
      b("Generate concise answers that cite numbered sources, and say so when the answer is not in the documents."),
      b("Work without paid services through an offline fallback mode."),
      b("Measure retrieval quality instead of judging it by eye."),

      h1("3. System Design"),
      h2("3.1 Pipeline"),
      table([2000, 7026], [
        ["Stage", "Description"],
        ["Load", "Read text from .txt/.md files, or extract page text from PDFs with pypdf."],
        ["Chunk", "Split each document into word windows (default 120 words, 30 overlap) so context is not cut at chunk boundaries."],
        ["Index", "Build a TF-IDF matrix (English stop words, unigrams and bigrams, sublinear term frequency)."],
        ["Retrieve", "Vectorise the question and rank chunks by cosine similarity; keep the top k."],
        ["Generate", "Send the numbered passages and the question to Claude with a grounding instruction; otherwise use the extractive fallback."],
        ["Present", "Show the answer, the mode used, and an expandable list of source passages with scores."],
      ]),
      p("", { spacing: { after: 60 } }),
      h2("3.2 Design decisions"),
      b("TF-IDF instead of neural embeddings: it needs no model download or API, is fast, and its behaviour is easy to explain. The retriever is isolated in one class so embeddings could replace it."),
      b("Overlapping chunks: sentences that straddle a boundary remain retrievable."),
      b("Grounding prompt: the system prompt restricts the model to the supplied context and requires citations, which reduces hallucination."),
      b("Graceful degradation: a missing key or an API error returns an extractive answer rather than crashing."),

      h1("4. Implementation"),
      p("The project is written in Python 3 and organised as a small package plus a Streamlit front end."),
      table([2600, 6426], [
        ["File", "Responsibility"],
        ["app.py", "Streamlit UI with Chat, Evaluation and About tabs; sidebar controls for key, model, chunk size, overlap and k."],
        ["rag/loader.py", "Converts uploaded bytes to text (PDF support)."],
        ["rag/chunker.py", "Overlapping word-window chunking with parameter validation."],
        ["rag/retriever.py", "TF-IDF index and cosine-similarity search returning scored hits."],
        ["rag/llm.py", "Prompt construction, Claude call, extractive fallback."],
        ["rag/evaluate.py", "Computes hit@k and mean reciprocal rank."],
        ["tests/test_rag.py", "Six pytest tests covering chunking, retrieval, fallback and evaluation."],
      ]),
      p("", { spacing: { after: 60 } }),
      p("Index construction is cached with st.cache_resource, so changing a slider rebuilds the index only when the documents or chunk settings change. Chat history is kept in st.session_state."),
      h2("4.1 Running the project"),
      code("pip install -r requirements.txt"),
      code("streamlit run app.py"),
      code("python -m pytest -q"),

      h1("5. Evaluation"),
      h2("5.1 Method"),
      p("Six questions were written over the two bundled sample documents. A retrieval counts as a hit if one of the top three chunks comes from the expected document and contains the expected keyword. Two metrics are reported: hit@3 (share of questions with a hit) and MRR (mean reciprocal rank of the first hit)."),
      h2("5.2 Results"),
      table([3000, 3000, 3026], [
        ["Questions", "Hit@3", "MRR"],
        ["6", "100%", "1.00"],
      ]),
      p("", { spacing: { after: 60 } }),
      p("All six automated tests pass, and the Streamlit app was smoke-tested headlessly: it loads, indexes the samples and returns a cited answer."),
      h2("5.3 Interpretation and caveats"),
      p("The score is strong but the evaluation set is small and the sample documents are short and distinct, so it shows the pipeline works rather than proving it generalises. Answer quality in Claude mode was not scored automatically; judging faithfulness would need a larger labelled set or a model-based grader."),

      h1("6. Limitations and Future Work"),
      b("TF-IDF matches words, not meaning, so paraphrased questions may retrieve poorly. Neural embeddings with a vector store (FAISS or Chroma) would help."),
      b("Scanned PDFs without a text layer need OCR."),
      b("Chunking is by word count; splitting on headings or sentences would respect structure better."),
      b("Add a re-ranking step and a faithfulness metric for the generated answers."),
      b("Persist the index to disk for large collections."),

      h1("7. Conclusion"),
      p("DocuMind shows the full RAG loop in a compact, testable codebase: ingest, chunk, index, retrieve, generate with citations, and evaluate. It gives users verifiable answers from their own documents and keeps working without any paid service."),

      h1("8. References"),
      b("Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS."),
      b("Salton, G. and Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing & Management."),
      b("Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12."),
      b("Streamlit documentation: https://docs.streamlit.io"),
      b("Anthropic API documentation: https://docs.claude.com"),
    ],
  }],
});
Packer.toBuffer(doc).then(buf => fs.writeFileSync("Capstone_Report.docx", buf));
