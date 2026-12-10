const queryInput = document.getElementById("queryInput");
const queryDropzone = document.getElementById("queryDropzone");
const queryPreviewWrap = document.getElementById("queryPreviewWrap");
const queryTitle = document.getElementById("queryTitle");
const saveToGallery = document.getElementById("saveToGallery");
const matchForm = document.getElementById("matchForm");
const matchBtn = document.getElementById("matchBtn");

const galleryInput = document.getElementById("galleryInput");
const galleryDropzone = document.getElementById("galleryDropzone");
const uploadStatus = document.getElementById("uploadStatus");
const clearGalleryBtn = document.getElementById("clearGalleryBtn");

const resultsSection = document.getElementById("resultsSection");
const closeResultsBtn = document.getElementById("closeResultsBtn");
const queryResultCard = document.getElementById("queryResultCard");
const matchesGrid = document.getElementById("matchesGrid");
const matchesHeading = document.getElementById("matchesHeading");

const galleryGrid = document.getElementById("galleryGrid");
const galleryCountBadge = document.getElementById("galleryCountBadge");
const categoryFilters = document.getElementById("categoryFilters");
const toastEl = document.getElementById("toast");

const CATEGORIES = [
  "Topwear",
  "Bottomwear",
  "Dress",
  "Footwear",
  "Bags",
  "Watches",
  "Jewellery",
  "Eyewear",
  "Belts",
  "Headwear",
  "Other",
];

const CATEGORY_COLORS = {
  Topwear: { bg: "rgba(99, 102, 241, 0.2)", text: "#a5b4fc", border: "rgba(99, 102, 241, 0.35)" },
  Bottomwear: { bg: "rgba(59, 130, 246, 0.2)", text: "#93c5fd", border: "rgba(59, 130, 246, 0.35)" },
  Dress: { bg: "rgba(236, 72, 153, 0.2)", text: "#f9a8d4", border: "rgba(236, 72, 153, 0.35)" },
  Footwear: { bg: "rgba(245, 158, 11, 0.2)", text: "#fcd34d", border: "rgba(245, 158, 11, 0.35)" },
  Bags: { bg: "rgba(16, 185, 129, 0.2)", text: "#6ee7b7", border: "rgba(16, 185, 129, 0.35)" },
  Watches: { bg: "rgba(6, 182, 212, 0.2)", text: "#67e8f9", border: "rgba(6, 182, 212, 0.35)" },
  Jewellery: { bg: "rgba(168, 85, 247, 0.2)", text: "#d8b4fe", border: "rgba(168, 85, 247, 0.35)" },
  Eyewear: { bg: "rgba(249, 115, 22, 0.2)", text: "#fdba74", border: "rgba(249, 115, 22, 0.35)" },
  Belts: { bg: "rgba(132, 204, 22, 0.2)", text: "#bef264", border: "rgba(132, 204, 22, 0.35)" },
  Headwear: { bg: "rgba(244, 63, 94, 0.2)", text: "#fda4af", border: "rgba(244, 63, 94, 0.35)" },
  Other: { bg: "rgba(148, 163, 184, 0.2)", text: "#cbd5e1", border: "rgba(148, 163, 184, 0.35)" },
};

let activeCategory = "All";

function renderCategoryBadge(category) {
  const label = CATEGORIES.includes(category) ? category : "Other";
  const c = CATEGORY_COLORS[label] || CATEGORY_COLORS.Other;
  return `<span class="cat-badge" style="background:${c.bg};color:${c.text};border-color:${c.border};">${escapeHtml(label)}</span>`;
}

function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.remove("hidden");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 3200);
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderQueryPreview(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    queryPreviewWrap.innerHTML = `<img src="${e.target.result}" class="query-preview-img" alt="Query preview" />`;
  };
  reader.readAsDataURL(file);
}

function setupDropzone(zone, input, onFiles) {
  ["dragenter", "dragover"].forEach((evt) =>
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
    })
  );
  zone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFiles(e.dataTransfer.files);
    }
  });
  input.addEventListener("change", () => {
    if (input.files && input.files.length > 0) {
      onFiles(input.files);
    }
  });
}

setupDropzone(queryDropzone, queryInput, (files) => {
  const dt = new DataTransfer();
  dt.items.add(files[0]);
  queryInput.files = dt.files;
  renderQueryPreview(files[0]);
});

setupDropzone(galleryDropzone, galleryInput, (files) => {
  uploadGalleryFiles(files);
});

async function uploadGalleryFiles(fileList) {
  const formData = new FormData();
  for (const f of fileList) {
    formData.append("images", f);
  }
  uploadStatus.textContent = `Indexing ${fileList.length} image(s)...`;
  try {
    const res = await fetch("/api/gallery/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");
    uploadStatus.textContent = `Added ${data.added.length} image(s)`;
    showToast(`Added ${data.added.length} image(s) to gallery!`);
    await loadGallery();
  } catch (err) {
    uploadStatus.textContent = "Upload failed";
    showToast(err.message);
  } finally {
    galleryInput.value = "";
  }
}

async function loadGallery() {
  const url =
    activeCategory === "All"
      ? "/api/gallery"
      : `/api/gallery?category=${encodeURIComponent(activeCategory)}`;
  const res = await fetch(url);
  const data = await res.json();

  // Also fetch total count if filtered
  const healthRes = await fetch("/api/health");
  const health = await healthRes.json();
  galleryCountBadge.textContent = `${health.gallery_count} item${health.gallery_count === 1 ? "" : "s"} in gallery`;

  if (!data.items || data.items.length === 0) {
    galleryGrid.innerHTML = `
      <div class="empty-state">
        <p>${activeCategory === "All" ? "Your gallery is empty." : `No items in ${escapeHtml(activeCategory)}.`}</p>
        <span>Add random fashion images above, then upload any query image to see visual matches!</span>
      </div>`;
    return;
  }

  galleryGrid.innerHTML = data.items
    .map(
      (item) => `
      <div class="item-card">
        <img src="${item.url}" class="item-thumb" alt="${escapeHtml(item.original_name)}" loading="lazy" />
        <div class="item-body">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
            ${renderCategoryBadge(item.predicted_class)}
            <span style="font-size:0.76rem; color:var(--muted);">${item.confidence}%</span>
          </div>
          <div class="item-title" title="${escapeHtml(item.title || item.original_name)}">
            ${escapeHtml(item.title || item.original_name)}
          </div>
          <div class="item-actions">
            <button class="btn-mini" onclick="matchByGalleryId('${item.id}')">Find Matches</button>
            <button class="btn-del" onclick="deleteGalleryItem('${item.id}')" title="Remove">&times;</button>
          </div>
        </div>
      </div>`
    )
    .join("");
}

function renderResults(data) {
  const q = data.query;
  const top3Html = (q.top3 || [])
    .map(
      (t) => `
      <div class="top3-row">
        <div class="top3-label">
          <span>${escapeHtml(t.category)}</span>
          <span>${t.confidence}%</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${t.confidence}%"></div></div>
      </div>`
    )
    .join("");

  queryResultCard.innerHTML = `
    <img src="${q.url}" alt="Query" />
    <div class="query-meta">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        ${renderCategoryBadge(q.predicted_class)}
        <strong>${q.confidence}%</strong>
      </div>
      ${q.title ? `<p style="font-size:0.84rem; margin-top:8px;">"${escapeHtml(q.title)}"</p>` : ""}
      <div class="model-tag">${escapeHtml(q.model_used)}</div>
      <div class="top3-list">${top3Html}</div>
    </div>`;

  if (!data.matches || data.matches.length === 0) {
    matchesHeading.textContent = "Closest Visual Matches (0 found — add more images to the gallery)";
    matchesGrid.innerHTML = `<div class="empty-state"><p>No other images in the gallery yet.</p><span>Upload a few more images to compare against!</span></div>`;
  } else {
    matchesHeading.textContent = `Top ${data.matches.length} Visual Match${data.matches.length === 1 ? "" : "es"}`;
    matchesGrid.innerHTML = data.matches
      .map(
        (m) => `
        <div class="item-card">
          <img src="${m.url}" class="item-thumb" alt="${escapeHtml(m.original_name)}" />
          <div class="item-body">
            <div class="sim-row">
              <span>Visual Match</span>
              <span>${m.similarity}%</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${m.similarity}%"></div></div>
            <div style="display:flex; justify-content:space-between; align-items:center; margin-top:4px;">
              ${renderCategoryBadge(m.predicted_class)}
              <span style="font-size:0.74rem; color:var(--muted);">${m.confidence}%</span>
            </div>
          </div>
        </div>`
      )
      .join("");
  }

  resultsSection.classList.remove("hidden");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

matchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!queryInput.files || queryInput.files.length === 0) {
    showToast("Please select a query image first.");
    return;
  }

  const formData = new FormData();
  formData.append("image", queryInput.files[0]);
  formData.append("title", queryTitle.value.trim());
  formData.append("save_to_gallery", saveToGallery.checked ? "true" : "false");

  matchBtn.disabled = true;
  matchBtn.textContent = "Matching...";
  try {
    const res = await fetch("/api/match", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Matching failed");
    renderResults(data);
    if (data.saved_to_gallery) {
      await loadGallery();
    }
  } catch (err) {
    showToast(err.message);
  } finally {
    matchBtn.disabled = false;
    matchBtn.textContent = "Find Visual Matches";
  }
});

window.matchByGalleryId = async (id) => {
  const formData = new FormData();
  formData.append("gallery_id", id);
  try {
    const res = await fetch("/api/match", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Match failed");
    renderResults(data);
  } catch (err) {
    showToast(err.message);
  }
};

window.deleteGalleryItem = async (id) => {
  const res = await fetch(`/api/gallery/${id}`, { method: "DELETE" });
  if (res.ok) {
    showToast("Removed from gallery");
    await loadGallery();
  }
};

clearGalleryBtn.addEventListener("click", async () => {
  if (!confirm("Clear all images from the gallery?")) return;
  const res = await fetch("/api/gallery/clear", { method: "POST" });
  if (res.ok) {
    resultsSection.classList.add("hidden");
    showToast("Gallery cleared");
    await loadGallery();
  }
});

closeResultsBtn.addEventListener("click", () => {
  resultsSection.classList.add("hidden");
});

categoryFilters.addEventListener("click", (e) => {
  const btn = e.target.closest(".pill");
  if (!btn) return;
  categoryFilters.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
  btn.classList.add("active");
  activeCategory = btn.dataset.category;
  loadGallery();
});

loadGallery();
