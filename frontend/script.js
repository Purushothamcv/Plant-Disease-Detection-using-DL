const form = document.getElementById("uploadForm");
const imageInput = document.getElementById("imageInput");
const resultDiv = document.getElementById("result");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = imageInput.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  resultDiv.textContent = "Predicting...";

  try {
    const response = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`Error: ${errText}`);
    }

    const data = await response.json();
    resultDiv.innerHTML = `
      🧪 <strong>${data.prediction}</strong><br />
      🔍 Confidence: ${Math.round(data.confidence * 100)}%
    `;
  } catch (err) {
    resultDiv.textContent = "Error predicting disease.";
    console.error("Prediction error:", err);
  }
});
