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
            btn.setAttribute("aria-pressed", String(isPassword));
        });
    });

    // 2b. Shared Login, Register & Email Verification client-side validation (mirrored server-side)
    const EMAIL_PATTERN = /^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$/;
    const NAME_PATTERN = /^[\p{L}]+(?:[ .'-]+[\p{L}]+)*\.?$/u;
    const SPECIAL_CHAR_PATTERN = /[^A-Za-z0-9\s]/;
    const TYPO_EMAIL_DOMAINS = {
        "gmail.cm": "gmail.com",
        "gmail.co": "gmail.com",
        "gmail.con": "gmail.com",
        "gmail.cmo": "gmail.com",
        "gmail.om": "gmail.com",
        "gmail.ocm": "gmail.com",
        "gmail.comm": "gmail.com",
        "gmail.coom": "gmail.com",
        "gmail.cim": "gmail.com",
        "gmail.vom": "gmail.com",
        "gamil.com": "gmail.com",
        "gamil.cm": "gmail.com",
        "gmial.com": "gmail.com",
        "gmial.cm": "gmail.com",
        "gmai.com": "gmail.com",
        "gmai.cm": "gmail.com",
        "gnail.com": "gmail.com",
        "gnail.cm": "gmail.com",
        "gmaill.com": "gmail.com",
        "gmaill.cm": "gmail.com",
        "gmal.com": "gmail.com",
        "gmal.cm": "gmail.com",
        "yahoo.cm": "yahoo.com",
        "yahoo.con": "yahoo.com",
        "yahoo.cmo": "yahoo.com",
        "yahoo.om": "yahoo.com",
        "yaho.com": "yahoo.com",
        "yaho.cm": "yahoo.com",
        "yhoo.com": "yahoo.com",
        "yhoo.cm": "yahoo.com",
        "yahooo.com": "yahoo.com",
        "hotmail.cm": "hotmail.com",
        "hotmail.con": "hotmail.com",
        "hotmail.cmo": "hotmail.com",
        "hotmai.com": "hotmail.com",
        "hotmai.cm": "hotmail.com",
        "hotmal.com": "hotmail.com",
        "hotmal.cm": "hotmail.com",
        "hotmial.com": "hotmail.com",
        "outlook.cm": "outlook.com",
        "outlook.con": "outlook.com",
        "outlook.cmo": "outlook.com",
        "outlok.com": "outlook.com",
        "outlok.cm": "outlook.com",
        "outllok.com": "outlook.com",
        "outloo.com": "outlook.com",
        "icloud.cm": "icloud.com",
        "icloud.con": "icloud.com",
        "iclod.com": "icloud.com",
        "iclod.cm": "icloud.com",
        "live.cm": "live.com",
        "live.con": "live.com",
        "protonmail.cm": "protonmail.com",
        "protonmail.con": "protonmail.com",
        "proton.cm": "proton.me",
        "proton.con": "proton.me",
    };
    const REAL_PROVIDER_DOMAINS = new Set([
        "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.in", "yahoo.co.uk",
        "hotmail.com", "hotmail.co.uk", "outlook.com", "live.com", "msn.com",
        "icloud.com", "me.com", "mac.com", "aol.com", "zoho.com", "proton.me",
        "protonmail.com", "mail.com", "email.com", "ymail.com", "gmx.com",
        "fastmail.com", "tutanota.com",
    ]);
    const MAJOR_PROVIDER_STEMS = {
        gmail: "gmail.com",
        yahoo: "yahoo.com",
        hotmail: "hotmail.com",
        outlook: "outlook.com",
        icloud: "icloud.com",
        protonmail: "protonmail.com",
    };
    const INVALID_TYPO_TLDS = new Set([
        "con", "cmo", "comm", "coom", "ocm", "cim", "vom", "om", "cmn",
        "orgg", "nett", "eddu", "gmai", "yaho", "local", "localhost",
        "internal", "invalid", "test", "example",
    ]);

    function normalizeFullName(value) {
        return String(value || "").trim().replace(/\s+/g, " ");
    }

    function damerauLevenshtein(a, b) {
        const la = a.length;
        const lb = b.length;
        const dp = Array.from({ length: la + 1 }, () => new Array(lb + 1).fill(0));
        for (let i = 0; i <= la; i += 1) dp[i][0] = i;
        for (let j = 0; j <= lb; j += 1) dp[0][j] = j;
        for (let i = 1; i <= la; i += 1) {
            for (let j = 1; j <= lb; j += 1) {
                const cost = a[i - 1] === b[j - 1] ? 0 : 1;
                dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
                if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
                    dp[i][j] = Math.min(dp[i][j], dp[i - 2][j - 2] + cost);
                }
            }
        }
        return dp[la][lb];
    }

    function getEmailValidationError(value) {
        const email = String(value || "").trim().toLowerCase();
        if (!email || email.length > 120 || !EMAIL_PATTERN.test(email)) {
            return "Please enter a valid email address.";
        }
        const parts = email.split("@");
        const localPart = parts[0];
        const domain = parts[1] || "";
        if (!localPart || localPart.startsWith(".") || localPart.endsWith(".") || localPart.indexOf("..") !== -1) {
            return "Please enter a valid email address.";
        }
        const domainLabels = domain.split(".");
        const tld = domainLabels[domainLabels.length - 1] || "";
        if (!/^[a-z]{2,63}$/.test(tld) || INVALID_TYPO_TLDS.has(tld)) {
            return "Please enter a valid email address.";
        }
        if (TYPO_EMAIL_DOMAINS[domain]) {
            return "Please enter a valid email address (did you mean @" + TYPO_EMAIL_DOMAINS[domain] + "?).";
        }
        if (domain.startsWith("gmail.") && domain !== "gmail.com" && domain !== "googlemail.com") {
            return "Please enter a valid email address (did you mean @gmail.com?).";
        }
        if (domainLabels.length === 2 && !REAL_PROVIDER_DOMAINS.has(domain)) {
            const stem = domainLabels[0];
            for (const [targetStem, targetDomain] of Object.entries(MAJOR_PROVIDER_STEMS)) {
                const dist = damerauLevenshtein(stem, targetStem);
                if (dist === 1 || (dist === 0 && (targetStem === "gmail" || targetStem === "icloud" || targetStem === "protonmail"))) {
                    return "Please enter a valid email address (did you mean @" + targetDomain + "?).";
                }
            }
        }
        return "";
    }

    function isValidEmailAddress(value) {
        return getEmailValidationError(value) === "";
    }

    function isValidFullName(value) {
        const name = normalizeFullName(value);
        return name.length >= 2 && name.length <= 100 && NAME_PATTERN.test(name);
    }

    function evaluatePasswordRules(password) {
        const pw = String(password || "");
        return {
            length: pw.length >= 8,
            upper: /[A-Z]/.test(pw),
            lower: /[a-z]/.test(pw),
            number: /[0-9]/.test(pw),
            special: SPECIAL_CHAR_PATTERN.test(pw),
        };
    }

    function getPasswordValidationError(password) {
        const rules = evaluatePasswordRules(password);
        if (!rules.length) return "Password must be at least 8 characters long.";
        if (!rules.upper) return "Password must include at least one uppercase letter (A-Z).";
        if (!rules.lower) return "Password must include at least one lowercase letter (a-z).";
        if (!rules.number) return "Password must include at least one number (0-9).";
        if (!rules.special) return "Password must include at least one special character (such as @, #, $, !).";
        return "";
    }

    function setFieldValidationState(inputEl, errorEl, message) {
        if (!inputEl || !errorEl) return true;
        if (message) {
            inputEl.classList.add("is-invalid");
            inputEl.setAttribute("aria-invalid", "true");
            errorEl.textContent = message;
            errorEl.hidden = false;
            return false;
        }
        inputEl.classList.remove("is-invalid");
        inputEl.removeAttribute("aria-invalid");
        errorEl.textContent = "";
        errorEl.hidden = true;
        return true;
    }

    const loginForm = document.getElementById("loginForm");
    if (loginForm) {
        const loginEmail = document.getElementById("email");
        const loginPassword = document.getElementById("password");
        const loginEmailError = document.getElementById("loginEmailError");
        const loginPasswordError = document.getElementById("loginPasswordError");
        const hasServerError = loginForm.getAttribute("data-has-error") === "true";
        let userInteracted = false;

        function clearLoginInputs(clearEmail) {
            if (clearEmail && loginEmail) {
                loginEmail.value = "";
            }
            if (loginPassword) {
                loginPassword.value = "";
            }
        }

        function guardAgainstBrowserAutofill(inputEl) {
            if (!inputEl) return;
            inputEl.readOnly = true;
            const unlock = function () {
                userInteracted = true;
                inputEl.readOnly = false;
            };
            inputEl.addEventListener("pointerdown", unlock, { once: true });
            inputEl.addEventListener("touchstart", unlock, { once: true });
            inputEl.addEventListener("focus", unlock, { once: true });
            inputEl.addEventListener("keydown", unlock, { once: true });
        }

        if (!hasServerError) {
            clearLoginInputs(true);
            guardAgainstBrowserAutofill(loginEmail);
            guardAgainstBrowserAutofill(loginPassword);
        } else {
            clearLoginInputs(false);
            guardAgainstBrowserAutofill(loginPassword);
        }

        // Defeat delayed browser password-manager autofill before user interaction.
        [80, 300].forEach(function (delayMs) {
            window.setTimeout(function () {
                if (!userInteracted) {
                    clearLoginInputs(!hasServerError);
                }
            }, delayMs);
        });

        window.addEventListener("pageshow", function (event) {
            if (event.persisted || !hasServerError) {
                userInteracted = false;
                clearLoginInputs(true);
                if (loginEmail && document.activeElement !== loginEmail) {
                    guardAgainstBrowserAutofill(loginEmail);
                }
                if (loginPassword && document.activeElement !== loginPassword) {
                    guardAgainstBrowserAutofill(loginPassword);
                }
            }
        });

        function validateLoginEmail() {
            const val = loginEmail ? loginEmail.value.trim() : "";
            if (!val) {
                return setFieldValidationState(loginEmail, loginEmailError, "Please enter your email address.");
            }
            const emailErr = getEmailValidationError(val);
            if (emailErr) {
                return setFieldValidationState(loginEmail, loginEmailError, emailErr);
            }
            return setFieldValidationState(loginEmail, loginEmailError, "");
        }

        function validateLoginPassword() {
            const val = loginPassword ? loginPassword.value : "";
            if (!val) {
                return setFieldValidationState(loginPassword, loginPasswordError, "Please enter your password.");
            }
            return setFieldValidationState(loginPassword, loginPasswordError, "");
        }

        if (loginEmail) {
            loginEmail.addEventListener("input", function () {
                if (loginEmail.classList.contains("is-invalid")) validateLoginEmail();
            });
            loginEmail.addEventListener("blur", function () {
                if (loginEmail.value.trim()) validateLoginEmail();
            });
        }

        if (loginPassword) {
            loginPassword.addEventListener("input", function () {
                if (loginPassword.classList.contains("is-invalid")) validateLoginPassword();
            });
        }

        loginForm.addEventListener("submit", function (e) {
            const okEmail = validateLoginEmail();
            const okPass = validateLoginPassword();
            if (!okEmail || !okPass) {
                e.preventDefault();
                if (!okEmail && loginEmail) {
                    loginEmail.focus();
                } else if (!okPass && loginPassword) {
                    loginPassword.focus();
                }
            }
        });
    }

    const registerForm = document.getElementById("registerForm");
    if (registerForm) {
        const regName = document.getElementById("name");
        const regEmail = document.getElementById("email");
        const regPassword = document.getElementById("password");
        const regConfirm = document.getElementById("confirm_password");

        const regNameError = document.getElementById("registerNameError");
        const regEmailError = document.getElementById("registerEmailError");
        const regPasswordError = document.getElementById("registerPasswordError");
        const regConfirmError = document.getElementById("registerConfirmError");
        const ruleElements = document.querySelectorAll("#passwordRequirements .password-rule[data-rule]");

        let submitAttempted = false;

        function updatePasswordChecklist(markUnmet) {
            if (!regPassword) return;
            const pw = regPassword.value;
            const rules = evaluatePasswordRules(pw);
            ruleElements.forEach(function (el) {
                const key = el.getAttribute("data-rule");
                const met = Boolean(rules[key]);
                el.classList.toggle("is-met", met);
                el.classList.toggle("is-unmet", Boolean(markUnmet && !met));
            });
        }

        function validateRegName() {
            const normalized = normalizeFullName(regName ? regName.value : "");
            if (!normalized) {
                return setFieldValidationState(regName, regNameError, "Full name is required.");
            }
            if (!isValidFullName(normalized)) {
                return setFieldValidationState(
                    regName,
                    regNameError,
                    "Please enter a valid full name using letters only (2-100 characters)."
                );
            }
            return setFieldValidationState(regName, regNameError, "");
        }

        function validateRegEmail() {
            const val = regEmail ? regEmail.value.trim() : "";
            const emailErr = getEmailValidationError(val);
            if (emailErr) {
                return setFieldValidationState(regEmail, regEmailError, emailErr);
            }
            return setFieldValidationState(regEmail, regEmailError, "");
        }

        function validateRegPassword() {
            const msg = getPasswordValidationError(regPassword ? regPassword.value : "");
            updatePasswordChecklist(submitAttempted || Boolean(msg && regPassword && regPassword.value.length > 0));
            return setFieldValidationState(regPassword, regPasswordError, msg);
        }

        function validateRegConfirm() {
            const pw = regPassword ? regPassword.value : "";
            const confirm = regConfirm ? regConfirm.value : "";
            if (!confirm) {
                return setFieldValidationState(regConfirm, regConfirmError, "Please confirm your password.");
            }
            if (pw !== confirm) {
                return setFieldValidationState(regConfirm, regConfirmError, "Passwords do not match.");
            }
            return setFieldValidationState(regConfirm, regConfirmError, "");
        }

        if (regName) {
            regName.addEventListener("blur", function () {
                regName.value = normalizeFullName(regName.value);
                if (regName.value || submitAttempted) validateRegName();
            });
            regName.addEventListener("input", function () {
                if (regName.classList.contains("is-invalid")) validateRegName();
            });
        }

        if (regEmail) {
            regEmail.addEventListener("blur", function () {
                regEmail.value = regEmail.value.trim();
                if (regEmail.value || submitAttempted) validateRegEmail();
            });
            regEmail.addEventListener("input", function () {
                if (regEmail.classList.contains("is-invalid")) validateRegEmail();
            });
        }

        if (regPassword) {
            regPassword.addEventListener("input", function () {
                updatePasswordChecklist(submitAttempted);
                if (regPassword.classList.contains("is-invalid") || submitAttempted) {
                    validateRegPassword();
                }
                if (regConfirm && (regConfirm.value.length > 0 || regConfirm.classList.contains("is-invalid"))) {
                    validateRegConfirm();
                }
            });
            regPassword.addEventListener("blur", function () {
                if (regPassword.value.length > 0 || submitAttempted) {
                    validateRegPassword();
                }
            });
        }

        if (regConfirm) {
            regConfirm.addEventListener("input", function () {
                if (regConfirm.value.length > 0 || regConfirm.classList.contains("is-invalid") || submitAttempted) {
                    validateRegConfirm();
                }
            });
            regConfirm.addEventListener("blur", function () {
                if (regConfirm.value.length > 0 || submitAttempted) {
                    validateRegConfirm();
                }
            });
        }

        registerForm.addEventListener("submit", function (e) {
            submitAttempted = true;
            if (regName) regName.value = normalizeFullName(regName.value);
            if (regEmail) regEmail.value = regEmail.value.trim();

            const okName = validateRegName();
            const okEmail = validateRegEmail();
            const okPass = validateRegPassword();
            const okConfirm = validateRegConfirm();

            if (!okName || !okEmail || !okPass || !okConfirm) {
                e.preventDefault();
                if (!okName && regName) regName.focus();
                else if (!okEmail && regEmail) regEmail.focus();
                else if (!okPass && regPassword) regPassword.focus();
                else if (!okConfirm && regConfirm) regConfirm.focus();
            }
        });
    }

    const verifyEmailForm = document.getElementById("verifyEmailForm");
    if (verifyEmailForm) {
        const verifyEmailInput = document.getElementById("verifyEmailInput");
        const otpInput = document.getElementById("otpInput");
        const verifyEmailError = document.getElementById("verifyEmailError");
        const verifyOtpError = document.getElementById("verifyOtpError");
        const resendForm = document.getElementById("resendVerificationForm");
        const resendEmailHidden = document.getElementById("resendEmailHidden");

        function syncResendEmail() {
            if (verifyEmailInput && resendEmailHidden) {
                resendEmailHidden.value = verifyEmailInput.value.trim();
            }
        }

        function validateVerifyEmail() {
            const val = verifyEmailInput ? verifyEmailInput.value.trim() : "";
            const emailErr = getEmailValidationError(val);
            return setFieldValidationState(verifyEmailInput, verifyEmailError, emailErr);
        }

        function validateVerifyOtp() {
            const otpVal = otpInput ? otpInput.value.replace(/\s+/g, "") : "";
            if (!/^[0-9]{6}$/.test(otpVal)) {
                return setFieldValidationState(otpInput, verifyOtpError, "Please enter the 6-digit verification code.");
            }
            return setFieldValidationState(otpInput, verifyOtpError, "");
        }

        if (verifyEmailInput) {
            verifyEmailInput.addEventListener("input", function () {
                syncResendEmail();
                if (verifyEmailInput.classList.contains("is-invalid")) validateVerifyEmail();
            });
            syncResendEmail();
        }

        if (otpInput) {
            otpInput.addEventListener("input", function () {
                otpInput.value = otpInput.value.replace(/[^0-9]/g, "").slice(0, 6);
                if (otpInput.classList.contains("is-invalid")) validateVerifyOtp();
            });
        }

        verifyEmailForm.addEventListener("submit", function (e) {
            if (verifyEmailInput) verifyEmailInput.value = verifyEmailInput.value.trim();
            syncResendEmail();
            const okEmail = validateVerifyEmail();
            const okOtp = validateVerifyOtp();
            if (!okEmail || !okOtp) {
                e.preventDefault();
                if (!okEmail && verifyEmailInput) verifyEmailInput.focus();
                else if (!okOtp && otpInput) otpInput.focus();
            }
        });

        if (resendForm) {
            resendForm.addEventListener("submit", function (e) {
                syncResendEmail();
                if (!validateVerifyEmail()) {
                    e.preventDefault();
                    if (verifyEmailInput) verifyEmailInput.focus();
                }
            });
        }
    }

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
