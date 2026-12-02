/**
 * TruthCheck AI – Frontend Controller
 * - Mobile navigation toggle
 * - Auth password Show/Hide toggles
 * - Two-column Detect workspace tabs, word counter, dropzones & Fetch API calls
 */

document.addEventListener("DOMContentLoaded", function () {
    // 1. Mobile navigation menu toggle
    const navToggle = document.getElementById("navToggle");
    const siteNav = document.getElementById("siteNav");

    if (navToggle && siteNav) {
        navToggle.addEventListener("click", function () {
            const isOpen = siteNav.classList.toggle("open");
            navToggle.setAttribute("aria-expanded", String(isOpen));
        });
    }

    // 2. Password show/hide toggle on Login & Register forms
    const passwordToggles = document.querySelectorAll(".password-toggle");
    passwordToggles.forEach(function (btn) {
        btn.addEventListener("click", function () {
            const targetId = btn.getAttribute("data-target");
            const input = targetId ? document.getElementById(targetId) : null;
            if (!input) return;

            const isPassword = input.type === "password";
            input.type = isPassword ? "text" : "password";
            btn.textContent = isPassword ? "Hide" : "Show";
            btn.setAttribute("aria-label", isPassword ? "Hide password" : "Show password");
        });
    });

    // 3. Detect workspace logic
    const predictForm = document.getElementById("predictForm");
    if (!predictForm) {
        return;
    }

    const tabButtons = document.querySelectorAll(".tab-btn[data-tab]");
    const tabPanels = document.querySelectorAll("[data-panel]");
    const languageSelect = document.getElementById("languageSelect");

    const newsText = document.getElementById("newsText");
    const textWordCount = document.getElementById("textWordCount");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const clearBtn = document.getElementById("clearBtn");
    const analyzingStatus = document.getElementById("analyzingStatus");

    const imageForm = document.getElementById("imageForm");
    const imageDropzone = document.getElementById("imageDropzone");
    const newsImage = document.getElementById("newsImage");
    const imageFileName = document.getElementById("imageFileName");
    const analyzeImageBtn = document.getElementById("analyzeImageBtn");
    const clearImageBtn = document.getElementById("clearImageBtn");
    const analyzingImageStatus = document.getElementById("analyzingImageStatus");

    const urlForm = document.getElementById("urlForm");
    const newsUrl = document.getElementById("newsUrl");
    const analyzeUrlBtn = document.getElementById("analyzeUrlBtn");
    const clearUrlBtn = document.getElementById("clearUrlBtn");
    const analyzingUrlStatus = document.getElementById("analyzingUrlStatus");

    const fileForm = document.getElementById("fileForm");
    const fileDropzone = document.getElementById("fileDropzone");
    const newsFile = document.getElementById("newsFile");
    const docFileName = document.getElementById("docFileName");
    const analyzeFileBtn = document.getElementById("analyzeFileBtn");
    const clearFileBtn = document.getElementById("clearFileBtn");
    const analyzingFileStatus = document.getElementById("analyzingFileStatus");

    const detectError = document.getElementById("detectError");
    const resultEmptyState = document.getElementById("resultEmptyState");
    const resultBox = document.getElementById("resultBox");
    const resultLabel = document.getElementById("resultLabel");
    const resultConfidence = document.getElementById("resultConfidence");
    const resultConfidenceBar = document.getElementById("resultConfidenceBar");
    const resultLanguage = document.getElementById("resultLanguage");
    const resultSourceText = document.getElementById("resultSourceText");
    const resultSourceNote = document.getElementById("resultSourceNote");
    const downloadReportBtn = document.getElementById("downloadReportBtn");
    const downloadReportStatus = document.getElementById("downloadReportStatus");
    const statTotal = document.getElementById("statTotal");
    const statReal = document.getElementById("statReal");
    const statFake = document.getElementById("statFake");
    const statChartReal = document.getElementById("statChartReal");
    const statChartFake = document.getElementById("statChartFake");
    const statChartSummary = document.getElementById("statChartSummary");
    const resultTranslationLine = document.getElementById("resultTranslationLine");
    const resultTranslationNotice = document.getElementById("resultTranslationNotice");
    const resultWarningsBox = document.getElementById("resultWarningsBox");
    const resultWarningsList = document.getElementById("resultWarningsList");
    const resultTextDetails = document.getElementById("resultTextDetails");
    const resultTextSummary = document.getElementById("resultTextSummary");
    const resultOriginalBox = document.getElementById("resultOriginalBox");
    const resultOriginalText = document.getElementById("resultOriginalText");
    const resultTranslatedBox = document.getElementById("resultTranslatedBox");
    const resultTranslatedText = document.getElementById("resultTranslatedText");

    let lastPredictionData = null;

    const STATUS_MESSAGES = {
        empty_input: "Please enter or upload readable news text before analyzing.",
        too_short: "Please provide at least 20 words for a reliable result.",
        unsupported_language: "This language is not supported for translation right now.",
        translation_failed: "Translation is currently unavailable. Please check your internet connection or try again later.",
        error: "Unable to analyze this input. Please check it and try again.",
    };

    function updateStatsDashboard(stats) {
        if (!stats || typeof stats.total !== "number") return;
        const total = Math.max(0, stats.total);
        const real = Math.max(0, stats.real || 0);
        const fake = Math.max(0, stats.fake || 0);

        if (statTotal) statTotal.textContent = String(total);
        if (statReal) statReal.textContent = String(real);
        if (statFake) statFake.textContent = String(fake);

        const realPct = total > 0 ? Number(((real * 100) / total).toFixed(1)) : 0;
        const fakePct = total > 0 ? Number(((fake * 100) / total).toFixed(1)) : 0;

        if (statChartReal) statChartReal.style.width = realPct + "%";
        if (statChartFake) statChartFake.style.width = fakePct + "%";
        if (statChartSummary) {
            statChartSummary.textContent = total > 0
                ? realPct + "% Real \u2022 " + fakePct + "% Fake"
                : "No predictions recorded yet";
        }
    }

    function resetResultToEmpty() {
        lastPredictionData = null;
        resultBox.hidden = true;
        if (resultConfidenceBar) {
            resultConfidenceBar.style.width = "0%";
            resultConfidenceBar.className = "result-bar-fill";
        }
        if (resultSourceNote) {
            resultSourceNote.hidden = true;
        }
        if (downloadReportStatus) {
            downloadReportStatus.hidden = true;
        }
        if (resultEmptyState) {
            resultEmptyState.hidden = false;
        }
    }

    function showError(message) {
        detectError.textContent = message;
        detectError.hidden = false;
        resetResultToEmpty();
    }

    function clearMessages() {
        detectError.hidden = true;
        detectError.textContent = "";
    }

    function getFriendlyError(data, fallbackMessage) {
        if (data && typeof data.error === "string" && data.error.trim()) {
            return data.error;
        }
        if (data && data.status && STATUS_MESSAGES[data.status]) {
            return STATUS_MESSAGES[data.status];
        }
        return fallbackMessage;
    }

    function getSelectedLanguage() {
        return languageSelect ? languageSelect.value : "auto";
    }

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
        return (bytes / (1024 * 1024)).toFixed(2) + " MB";
    }

    function updateSelectedFileLabel(inputEl, labelEl) {
        if (!inputEl || !labelEl) return;
        if (inputEl.files && inputEl.files.length > 0) {
            const file = inputEl.files[0];
            labelEl.textContent = "Selected: " + file.name + " (" + formatFileSize(file.size) + ")";
            labelEl.hidden = false;
        } else {
            labelEl.textContent = "";
            labelEl.hidden = true;
        }
    }

    function wireDropzone(dropzoneEl, inputEl, labelEl) {
        if (!dropzoneEl || !inputEl) return;

        inputEl.addEventListener("change", function () {
            clearMessages();
            updateSelectedFileLabel(inputEl, labelEl);
        });

        ["dragenter", "dragover"].forEach(function (evtName) {
            dropzoneEl.addEventListener(evtName, function (e) {
                e.preventDefault();
                dropzoneEl.classList.add("drag-over");
            });
        });

        ["dragleave", "drop"].forEach(function (evtName) {
            dropzoneEl.addEventListener(evtName, function (e) {
                e.preventDefault();
                dropzoneEl.classList.remove("drag-over");
            });
        });

        dropzoneEl.addEventListener("drop", function (e) {
            if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                inputEl.files = e.dataTransfer.files;
                clearMessages();
                updateSelectedFileLabel(inputEl, labelEl);
            }
        });
    }

    function updateWordCount() {
        if (!newsText || !textWordCount) return;
        const trimmed = newsText.value.trim();
        const words = trimmed ? trimmed.split(/\s+/).length : 0;
        textWordCount.textContent = words === 1 ? "1 word" : words + " words";
    }

    function switchTab(targetTab) {
        tabButtons.forEach(function (btn) {
            const active = btn.getAttribute("data-tab") === targetTab;
            btn.classList.toggle("active", active);
            btn.setAttribute("aria-selected", String(active));
        });
        tabPanels.forEach(function (panel) {
            panel.hidden = panel.getAttribute("data-panel") !== targetTab;
        });
        clearMessages();
    }

    function renderResult(data) {
        const label = data.prediction || data.label || "";
        const confValue = Math.max(0, Math.min(100, Number(data.confidence) || 0));
        resultLabel.textContent = label;
        resultLabel.className = label === "Real" ? "badge badge-real" : "badge badge-fake";
        resultConfidence.textContent = confValue.toFixed(2) + "%";
        if (resultConfidenceBar) {
            resultConfidenceBar.style.width = confValue.toFixed(1) + "%";
            resultConfidenceBar.className = label === "Real" ? "result-bar-fill is-real" : "result-bar-fill is-fake";
        }

        let langName = "Language not detected";
        if (data.detected_language && data.detected_language.name) {
            const rawCode = String(data.detected_language.code || "").toLowerCase();
            const rawName = String(data.detected_language.name).trim();
            if (rawCode && rawCode !== "unknown" && rawName && rawName.toLowerCase() !== "unknown") {
                langName = rawName;
            }
        }
        resultLanguage.textContent = langName;

        if (resultSourceText) {
            const src = data.source_info;
            if (src && src.available && src.domain) {
                if (src.name) {
                    resultSourceText.textContent = "Source: " + src.name + " \u2022 Domain: " + src.domain;
                } else {
                    resultSourceText.textContent = "Domain: " + src.domain;
                }
                if (resultSourceNote) resultSourceNote.hidden = false;
            } else {
                resultSourceText.textContent = "Source information unavailable";
                if (resultSourceNote) resultSourceNote.hidden = true;
            }
        }

        lastPredictionData = data;
        updateStatsDashboard(data.stats);

        const usedTranslation = Boolean(data.translation_used);
        if (usedTranslation) {
            resultTranslationLine.textContent = "Translated from " + langName + " to English before analysis";
            resultTranslationLine.hidden = false;
            resultTranslationNotice.hidden = false;
        } else {
            resultTranslationLine.textContent = "";
            resultTranslationLine.hidden = true;
            resultTranslationNotice.hidden = true;
        }

        resultWarningsList.innerHTML = "";
        const filteredWarnings = Array.isArray(data.warnings)
            ? data.warnings.filter(function (w) {
                return !(usedTranslation && w.indexOf("Translation-assisted prediction") === 0);
            })
            : [];

        if (filteredWarnings.length > 0) {
            filteredWarnings.forEach(function (warningText) {
                const li = document.createElement("li");
                li.textContent = warningText;
                resultWarningsList.appendChild(li);
            });
            resultWarningsBox.hidden = false;
        } else {
            resultWarningsBox.hidden = true;
        }

        const original = data.original_text || data.extracted_text || "";
        const translated = usedTranslation && data.translated_text ? data.translated_text : "";

        if (original || translated) {
            resultTextSummary.textContent = translated
                ? "View Original & Translated English Text"
                : "View Original / Extracted Text";

            if (original) {
                resultOriginalText.textContent = original;
                resultOriginalBox.hidden = false;
            } else {
                resultOriginalBox.hidden = true;
            }

            if (translated) {
                resultTranslatedText.textContent = translated;
                resultTranslatedBox.hidden = false;
            } else {
                resultTranslatedBox.hidden = true;
            }

            resultTextDetails.open = false;
            resultTextDetails.hidden = false;
        } else {
            resultTextDetails.hidden = true;
        }

        if (resultEmptyState) {
            resultEmptyState.hidden = true;
        }
        resultBox.hidden = false;
    }

    async function parseJsonSafely(response) {
        try {
            return await response.json();
        } catch (err) {
            return null;
        }
    }

    // Wire tabs, word counter, dropzones, and clear buttons
    tabButtons.forEach(function (btn) {
        btn.addEventListener("click", function () {
            switchTab(btn.getAttribute("data-tab"));
        });
    });

    if (newsText) {
        newsText.addEventListener("input", updateWordCount);
        updateWordCount();
    }

    wireDropzone(imageDropzone, newsImage, imageFileName);
    wireDropzone(fileDropzone, newsFile, docFileName);

    if (downloadReportBtn) {
        downloadReportBtn.addEventListener("click", async function () {
            if (!lastPredictionData) {
                showError("Run an analysis first before downloading a PDF report.");
                return;
            }

            downloadReportBtn.disabled = true;
            if (downloadReportStatus) downloadReportStatus.hidden = false;

            try {
                const response = await fetch("/download-report", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(lastPredictionData),
                });

                if (response.status === 401) {
                    window.location.href = "/login";
                    return;
                }

                if (!response.ok) {
                    const errData = await parseJsonSafely(response);
                    showError(getFriendlyError(errData, "Could not generate the PDF report. Please try again."));
                    return;
                }

                const blob = await response.blob();
                let filename = "truthcheck-ai-report.pdf";
                const disp = response.headers.get("Content-Disposition") || "";
                const match = disp.match(/filename="?([^";]+)"?/i);
                if (match && match[1]) {
                    filename = match[1];
                }

                const blobUrl = URL.createObjectURL(blob);
                const anchor = document.createElement("a");
                anchor.href = blobUrl;
                anchor.download = filename;
                document.body.appendChild(anchor);
                anchor.click();
                document.body.removeChild(anchor);
                URL.revokeObjectURL(blobUrl);
            } catch (err) {
                showError("Network error while downloading the PDF report. Please try again.");
            } finally {
                downloadReportBtn.disabled = false;
                if (downloadReportStatus) downloadReportStatus.hidden = true;
            }
        });
    }

    if (clearBtn) {
        clearBtn.addEventListener("click", function () {
            newsText.value = "";
            updateWordCount();
            if (languageSelect) languageSelect.value = "auto";
            clearMessages();
            resetResultToEmpty();
            newsText.focus();
        });
    }

    if (clearImageBtn) {
        clearImageBtn.addEventListener("click", function () {
            if (newsImage) newsImage.value = "";
            updateSelectedFileLabel(newsImage, imageFileName);
            clearMessages();
            resetResultToEmpty();
        });
    }

    if (clearUrlBtn) {
        clearUrlBtn.addEventListener("click", function () {
            if (newsUrl) newsUrl.value = "";
            clearMessages();
            resetResultToEmpty();
            if (newsUrl) newsUrl.focus();
        });
    }

    if (clearFileBtn) {
        clearFileBtn.addEventListener("click", function () {
            if (newsFile) newsFile.value = "";
            updateSelectedFileLabel(newsFile, docFileName);
            clearMessages();
            resetResultToEmpty();
        });
    }

    // Flow 1: News Text (/predict)
    predictForm.addEventListener("submit", async function (event) {
        event.preventDefault();
        clearMessages();

        const text = newsText.value.trim();
        if (!text) {
            showError(STATUS_MESSAGES.empty_input);
            return;
        }

        analyzeBtn.disabled = true;
        analyzingStatus.hidden = false;

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: text, language: getSelectedLanguage() }),
            });

            if (response.status === 401) {
                window.location.href = "/login";
                return;
            }

            const data = await parseJsonSafely(response);
            if (!response.ok || !data) {
                showError(getFriendlyError(data, "Unable to analyze the text. Please try again."));
                return;
            }

            renderResult(data);
        } catch (error) {
            showError("Network error while contacting the server. Please try again.");
        } finally {
            analyzeBtn.disabled = false;
            analyzingStatus.hidden = true;
        }
    });

    // Flow 2: Image / OCR (/analyze-image)
    if (imageForm) {
        imageForm.addEventListener("submit", async function (event) {
            event.preventDefault();
            clearMessages();

            if (!newsImage.files || newsImage.files.length === 0) {
                showError("Please choose an image file (PNG, JPG, JPEG, or WEBP).");
                return;
            }

            const formData = new FormData();
            formData.append("image", newsImage.files[0]);
            formData.append("language", getSelectedLanguage());

            analyzeImageBtn.disabled = true;
            analyzingImageStatus.hidden = false;

            try {
                const response = await fetch("/analyze-image", {
                    method: "POST",
                    body: formData,
                });

                if (response.status === 401) {
                    window.location.href = "/login";
                    return;
                }

                const data = await parseJsonSafely(response);
                if (!response.ok || !data) {
                    showError(getFriendlyError(data, "Unable to analyze the image. Please try again."));
                    return;
                }

                renderResult(data);
            } catch (error) {
                showError("Network error while uploading the image. Please try again.");
            } finally {
                analyzeImageBtn.disabled = false;
                analyzingImageStatus.hidden = true;
            }
        });
    }

    // Flow 3: Article URL (/analyze-url)
    if (urlForm) {
        urlForm.addEventListener("submit", async function (event) {
            event.preventDefault();
            clearMessages();

            const urlValue = newsUrl.value.trim();
            if (!urlValue) {
                showError("Please enter a news article URL.");
                return;
            }

            analyzeUrlBtn.disabled = true;
            analyzingUrlStatus.hidden = false;

            try {
                const response = await fetch("/analyze-url", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ url: urlValue, language: getSelectedLanguage() }),
                });

                if (response.status === 401) {
                    window.location.href = "/login";
                    return;
                }

                const data = await parseJsonSafely(response);
                if (!response.ok || !data) {
                    showError(getFriendlyError(data, "Unable to analyze the URL. Please try again."));
                    return;
                }

                renderResult(data);
            } catch (error) {
                showError("Network error while fetching the URL. Please try again.");
            } finally {
                analyzeUrlBtn.disabled = false;
                analyzingUrlStatus.hidden = true;
            }
        });
    }

    // Flow 4: Document Upload (/analyze-file)
    if (fileForm) {
        fileForm.addEventListener("submit", async function (event) {
            event.preventDefault();
            clearMessages();

            if (!newsFile.files || newsFile.files.length === 0) {
                showError("Please choose a document file (.txt, .pdf, .docx, .md, or .csv).");
                return;
            }

            const formData = new FormData();
            formData.append("file", newsFile.files[0]);
            formData.append("language", getSelectedLanguage());

            analyzeFileBtn.disabled = true;
            analyzingFileStatus.hidden = false;

            try {
                const response = await fetch("/analyze-file", {
                    method: "POST",
                    body: formData,
                });

                if (response.status === 401) {
                    window.location.href = "/login";
                    return;
                }

                const data = await parseJsonSafely(response);
                if (!response.ok || !data) {
                    showError(getFriendlyError(data, "Unable to analyze the uploaded file. Please try again."));
                    return;
                }

                renderResult(data);
            } catch (error) {
                showError("Network error while uploading the file. Please try again.");
            } finally {
                analyzeFileBtn.disabled = false;
                analyzingFileStatus.hidden = true;
            }
        });
    }
});
