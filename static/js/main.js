/**
 * TruthCheck – Main JavaScript
 * Handles responsive mobile navigation toggle and AJAX analysis on /detect
 * (text, image upload/OCR, and URL analysis).
 */

document.addEventListener("DOMContentLoaded", function () {
    // 1. Mobile navigation toggle
    const navToggle = document.getElementById("navToggle");
    const siteNav = document.getElementById("siteNav");

    if (navToggle && siteNav) {
        navToggle.addEventListener("click", function () {
            const isOpen = siteNav.classList.toggle("open");
            navToggle.setAttribute("aria-expanded", String(isOpen));
        });
    }

    // 2. Detect page handlers
    const predictForm = document.getElementById("predictForm");
    if (!predictForm) {
        return;
    }

    const languageSelect = document.getElementById("languageSelect");
    const newsText = document.getElementById("newsText");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const clearBtn = document.getElementById("clearBtn");
    const analyzingStatus = document.getElementById("analyzingStatus");

    const imageForm = document.getElementById("imageForm");
    const newsImage = document.getElementById("newsImage");
    const analyzeImageBtn = document.getElementById("analyzeImageBtn");
    const analyzingImageStatus = document.getElementById("analyzingImageStatus");

    const urlForm = document.getElementById("urlForm");
    const newsUrl = document.getElementById("newsUrl");
    const analyzeUrlBtn = document.getElementById("analyzeUrlBtn");
    const analyzingUrlStatus = document.getElementById("analyzingUrlStatus");

    const detectError = document.getElementById("detectError");
    const resultBox = document.getElementById("resultBox");
    const resultLabel = document.getElementById("resultLabel");
    const resultConfidence = document.getElementById("resultConfidence");
    const resultLanguage = document.getElementById("resultLanguage");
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
    const resultStandardNote = document.getElementById("resultStandardNote");

    const STATUS_MESSAGES = {
        empty_input: "Please enter or upload readable news text before analyzing.",
        too_short: "Please provide at least 20 words for a reliable result.",
        unsupported_language: "This language is not supported for translation right now.",
        translation_failed: "Translation is currently unavailable. Please check your internet connection or try again later.",
        error: "Unable to analyze this input. Please check it and try again.",
    };

    function showError(message) {
        detectError.textContent = message;
        detectError.hidden = false;
        resultBox.hidden = true;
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

    function renderResult(data) {
        const label = data.prediction || data.label || "";
        resultLabel.textContent = label;
        resultLabel.className = label === "Real" ? "label-real" : "label-fake";
        resultConfidence.textContent = Number(data.confidence).toFixed(2) + "%";

        let langName = "Unknown";
        if (data.detected_language && data.detected_language.name) {
            langName = data.detected_language.name;
            if (typeof data.detected_language.confidence === "number" && data.detected_language.confidence > 0) {
                const pct = Math.round(data.detected_language.confidence * 100);
                resultLanguage.textContent = `${langName} (${pct}%)`;
            } else {
                resultLanguage.textContent = langName;
            }
        } else {
            resultLanguage.textContent = "Unknown";
        }

        const usedTranslation = Boolean(data.translation_used);
        if (usedTranslation) {
            resultTranslationLine.textContent = `Translated from ${langName} to English before analysis`;
            resultTranslationLine.hidden = false;
            resultTranslationNotice.hidden = false;
            resultStandardNote.hidden = true;
        } else {
            resultTranslationLine.textContent = "";
            resultTranslationLine.hidden = true;
            resultTranslationNotice.hidden = true;
            resultStandardNote.hidden = false;
        }

        // Filter out the duplicate generic translation warning when the dedicated notice is already shown.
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

        resultBox.hidden = false;
    }

    async function parseJsonSafely(response) {
        try {
            return await response.json();
        } catch (err) {
            return null;
        }
    }

    if (clearBtn) {
        clearBtn.addEventListener("click", function () {
            newsText.value = "";
            if (newsImage) newsImage.value = "";
            if (newsUrl) newsUrl.value = "";
            if (languageSelect) languageSelect.value = "auto";
            clearMessages();
            resultBox.hidden = true;
            analyzingStatus.hidden = true;
            newsText.focus();
        });
    }

    // Text analysis
    predictForm.addEventListener("submit", async function (event) {
        event.preventDefault();
        clearMessages();
        resultBox.hidden = true;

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

    // Image / OCR analysis
    if (imageForm) {
        imageForm.addEventListener("submit", async function (event) {
            event.preventDefault();
            clearMessages();
            resultBox.hidden = true;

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

    // URL analysis
    if (urlForm) {
        urlForm.addEventListener("submit", async function (event) {
            event.preventDefault();
            clearMessages();
            resultBox.hidden = true;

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
});
