// Ocean Gate - JavaScript Client Controller

document.addEventListener("DOMContentLoaded", () => {
    // State Variables
    let isScanning = false;
    let scanInterval = null;
    let currentImgUrl = null;

    // DOM Elements
    const bubblesBg = document.getElementById("bubblesBg");
    const gateBubbles = document.getElementById("gateBubbles");
    
    // File Upload elements
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const dropzoneContent = document.getElementById("dropzoneContent");
    const previewContainer = document.getElementById("previewContainer");
    const imagePreview = document.getElementById("imagePreview");
    
    // Presets
    const presetCards = document.querySelectorAll(".preset-card");
    
    // Door Portal elements
    const gateScene = document.getElementById("gateScene");
    const statusText = document.getElementById("statusText");
    const statusDot = document.getElementById("statusDot");
    const gateLight = document.getElementById("gateLight");
    const scanPercentage = document.getElementById("scanPercentage");
    const aquariumFish = document.getElementById("aquariumFish");
    
    // Results elements
    const resultsContainer = document.getElementById("resultsContainer");
    const resultPlaceholder = document.getElementById("resultPlaceholder");
    const resultCard = document.getElementById("resultCard");
    const resSpecies = document.getElementById("resSpecies");
    const resScientific = document.getElementById("resScientific");
    const resCategory = document.getElementById("resCategory");
    const resConfidenceBar = document.getElementById("resConfidenceBar");
    const resConfidence = document.getElementById("resConfidence");
    const resDescription = document.getElementById("resDescription");
    const resFunFact = document.getElementById("resFunFact");
    const btnReset = document.getElementById("btnReset");

    // Initialize Animations
    startBubbleGenerator(bubblesBg, 16, 600);
    startBubbleGenerator(gateBubbles, 6, 1500, true);

    // --- Background Bubble System ---
    function startBubbleGenerator(container, maxBubbles, intervalMs, isMini = false) {
        setInterval(() => {
            if (container.children.length >= maxBubbles) {
                container.removeChild(container.firstChild);
            }
            createBubble(container, isMini);
        }, intervalMs);
    }

    function createBubble(container, isMini = false) {
        const bubble = document.createElement("div");
        bubble.classList.add("bubble-particle");
        
        // Randomize characteristics
        const size = isMini 
            ? Math.random() * 8 + 4 
            : Math.random() * 26 + 8;
        const left = Math.random() * 100;
        const duration = isMini
            ? Math.random() * 4 + 3
            : Math.random() * 6 + 6;
        const delay = Math.random() * 2;
        const sway = (Math.random() * 60) - 30; // -30px to 30px
        
        bubble.style.setProperty("--duration", `${duration}s`);
        bubble.style.setProperty("--delay", `${delay}s`);
        bubble.style.setProperty("--sway", `${sway}px`);
        bubble.style.width = `${size}px`;
        bubble.style.height = `${size}px`;
        bubble.style.left = `${left}%`;
        
        container.appendChild(bubble);
    }

    // --- Drag and Drop Logic ---
    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            if (isScanning) return;
            dropzone.classList.add("highlight");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.remove("highlight");
        }, false);
    });

    dropzone.addEventListener("drop", (e) => {
        if (isScanning) return;
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files.length > 0) {
            handleUploadedFile(files[0]);
        }
    });

    dropzone.addEventListener("click", () => {
        if (isScanning) return;
        fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
        const files = e.target.files;
        if (files && files.length > 0) {
            handleUploadedFile(files[0]);
        }
    });

    // --- Handle Upload Process ---
    function handleUploadedFile(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please upload a valid image file.");
            return;
        }

        // Create preview URL
        if (currentImgUrl) {
            URL.revokeObjectURL(currentImgUrl);
        }
        currentImgUrl = URL.createObjectURL(file);
        
        // Show Preview
        imagePreview.src = currentImgUrl;
        dropzoneContent.hidden = true;
        previewContainer.removeAttribute("hidden");

        // Run Inference
        runBiometricInference(file, null);
    }

    // --- Presets Click Handler ---
    presetCards.forEach(card => {
        card.addEventListener("click", (e) => {
            e.stopPropagation(); // prevent triggering dropzone file dialog
            if (isScanning) return;

            const filename = card.getAttribute("data-filename");
            const sampleUrl = `/static/samples/${filename}`;

            // Show preset in preview container
            imagePreview.src = sampleUrl;
            dropzoneContent.hidden = true;
            previewContainer.removeAttribute("hidden");

            // Run Preset Inference
            runBiometricInference(null, filename);
        });
    });

    // --- Core Inference and Portal Controller ---
    function runBiometricInference(file, presetFilename) {
        isScanning = true;
        
        // Set Scanner visual states
        dropzone.classList.add("scanning");
        gateScene.classList.add("scanning");
        gateScene.classList.remove("open"); // ensure door is closed
        
        // Adjust status overlays
        statusText.textContent = "SCANNING BIOMETRICS...";
        statusDot.className = "indicator-dot orange";
        scanPercentage.removeAttribute("hidden");
        
        // Reset results interface
        resultCard.hidden = true;
        resultPlaceholder.style.display = "flex";

        // Start progress text countdown counter
        let progress = 0;
        scanPercentage.textContent = "0%";
        clearInterval(scanInterval);
        
        scanInterval = setInterval(() => {
            if (progress < 98) {
                // Slower near the end
                progress += Math.floor(Math.random() * 8) + 1;
                if (progress > 98) progress = 98;
                scanPercentage.textContent = `${progress}%`;
            }
        }, 140);

        // Prep API request
        let apiPromise;
        if (presetFilename) {
            // Preset endpoint
            apiPromise = fetch(`/api/predict-preset?name=${encodeURIComponent(presetFilename)}`)
                .then(res => {
                    if (!res.ok) throw new Error("Preset scan failed.");
                    return res.json();
                });
        } else {
            // Upload endpoint
            const formData = new FormData();
            formData.append("file", file);
            apiPromise = fetch("/api/predict", {
                method: "POST",
                body: formData
            }).then(res => {
                if (!res.ok) throw new Error("Upload scan failed.");
                return res.json();
            });
        }

        const scanStartTime = Date.now();
        const minimumScanDuration = 2200; // Force at least 2.2s for beautiful visual sweep

        apiPromise.then(data => {
            const elapsedTime = Date.now() - scanStartTime;
            const remainingTime = Math.max(0, minimumScanDuration - elapsedTime);

            // Wait for minimum scan duration to complete the animation
            setTimeout(() => {
                clearInterval(scanInterval);
                scanPercentage.textContent = "100%";
                setTimeout(() => {
                    finalizeScanSuccess(data);
                }, 300);
            }, remainingTime);

        }).catch(err => {
            console.error(err);
            clearInterval(scanInterval);
            setTimeout(() => {
                finalizeScanFailure(err.message);
            }, 600);
        });
    }

    // --- On Successful Classification ---
    function finalizeScanSuccess(data) {
        isScanning = false;
        
        // Clear scanner classes
        dropzone.classList.remove("scanning");
        gateScene.classList.remove("scanning");
        scanPercentage.hidden = true;

        const prediction = data.top_prediction;
        const confidence = prediction.confidence;

        if (confidence > 0.1) {
            // Update Door Status -> ACCESS GRANTED
            statusText.textContent = "ACCESS GRANTED";
            statusDot.className = "indicator-dot green";
            
            // Set fish image in aquarium to match the visitor
            aquariumFish.src = imagePreview.src;
            
            // Animate door opening!
            setTimeout(() => {
                gateScene.classList.add("open");
            }, 200);

            // Render Results Card
            resSpecies.textContent = prediction.species.replace("CommonCarp", "Common Carp").replace("SilverCarp", "Silver Carp");
            resScientific.textContent = prediction.scientific_name;
            resCategory.textContent = prediction.category;
            resConfidence.textContent = `${(confidence * 100).toFixed(1)}% match confidence`;
            
            // Set glowing color style based on species metadata
            resCategory.style.borderColor = prediction.color;
            resCategory.style.color = prediction.color;
            resCategory.style.background = `${prediction.color}15`;
            
            // Populate text
            resDescription.textContent = prediction.description;
            resFunFact.textContent = prediction.fun_fact;
            
            // Fade placeholder and show result card
            resultPlaceholder.style.display = "none";
            resultCard.removeAttribute("hidden");

            // Animate confidence progress bar fill
            resConfidenceBar.style.width = "0%";
            setTimeout(() => {
                resConfidenceBar.style.width = `${confidence * 100}%`;
                resConfidenceBar.style.background = `linear-gradient(90deg, ${prediction.color}, #0072FF)`;
                resConfidenceBar.style.boxShadow = `0 0 10px ${prediction.color}80`;
            }, 100);

        } else {
            finalizeScanFailure("Unknown Species - Matching accuracy too low to grant entry.");
        }
    }

    // --- On Scan Failure ---
    function finalizeScanFailure(errorMessage) {
        isScanning = false;
        
        // Reset scanner states
        dropzone.classList.remove("scanning");
        gateScene.classList.remove("scanning");
        scanPercentage.hidden = true;
        
        // Update Door Status -> ACCESS DENIED
        statusText.textContent = "ACCESS DENIED";
        statusDot.className = "indicator-dot red";

        // Display failure text in results
        resultPlaceholder.style.display = "none";
        resultCard.removeAttribute("hidden");
        
        resSpecies.textContent = "Scan Rejected";
        resScientific.textContent = "Incompatible Biometrics";
        resCategory.textContent = "UNIDENTIFIED";
        resCategory.style.borderColor = "var(--danger)";
        resCategory.style.color = "var(--danger)";
        resCategory.style.background = "rgba(255, 77, 77, 0.1)";
        
        resConfidence.textContent = "0.0% match";
        resConfidenceBar.style.width = "0%";
        
        resDescription.textContent = errorMessage || "The biometric sensor failed to classify the fish image correctly. Please try a clearer picture with better lighting.";
        
        // Hide fun fact box for failures
        document.getElementById("resFunFactContainer").style.display = "none";
    }

    // --- Reset Portal Button Event ---
    btnReset.addEventListener("click", resetPortal);

    function resetPortal() {
        if (isScanning) return;
        
        // Close doors
        gateScene.classList.remove("open");
        
        // Re-lock access
        statusText.textContent = "ACCESS LOCKED";
        statusDot.className = "indicator-dot red";
        
        // Reset upload zone
        if (currentImgUrl) {
            URL.revokeObjectURL(currentImgUrl);
            currentImgUrl = null;
        }
        imagePreview.src = "";
        previewContainer.hidden = true;
        dropzoneContent.removeAttribute("hidden");
        fileInput.value = "";
        
        // Reset results card
        resultCard.hidden = true;
        resultPlaceholder.style.display = "flex";
        
        // Restore elements
        document.getElementById("resFunFactContainer").style.display = "flex";
        resConfidenceBar.style.width = "0%";
        aquariumFish.src = "";
    }
});
