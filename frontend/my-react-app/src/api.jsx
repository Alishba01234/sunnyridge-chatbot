const BASE_URL = "http://127.0.0.1:8000";

export async function uploadFiles(files) {
  const formData = new FormData();
  files.forEach(file => formData.append("files", file));

  const res = await fetch(`${BASE_URL}/upload`, {
    method: "POST",
    body: formData
  });

  return res.json();
}

export async function indexDocuments() {
  const res = await fetch(`${BASE_URL}/index`, {
    method: "POST"
  });

  return res.json();
}

export async function askQuestion(question) {
  const res = await fetch(`${BASE_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question })
  });

  return res.json();
}