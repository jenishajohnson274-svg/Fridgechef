(() => {
  "use strict";

  const WELCOME_MESSAGE = "Hi! Welcome to FridgeChef. How can I help you today?";

  const QUICK_PROMPTS = [
    "What can I cook today?",
    "Reduce food waste",
    "Quick budget meals",
    "Spinach & paneer ideas"
  ];

  const SAMPLE_RESPONSES = [
    {
      keywords: ["hi", "hello", "hey", "good morning", "good evening", "namaste"],
      reply:
        "Hello! 🍳 I'm your FridgeChef AI Assistant. Tell me what ingredients you have in your fridge, ask for a quick budget meal, or get tips to use up items before they expire!"
    },
    {
      keywords: ["spinach", "paneer", "palak", "cheese", "cottage"],
      reply:
        "Spinach and paneer are a classic match! 🥬 You can whip up creamy Palak Paneer in about 25 minutes, or make crispy Spiced Paneer Toast if you're short on time. Want another quick vegetarian idea?"
    },
    {
      keywords: ["egg", "eggs", "omelette", "breakfast", "morning", "oats", "poha"],
      reply:
        "For a speedy meal, try a protein-packed Masala Omelette (10 mins), comforting Kanda Poha, or creamy Overnight Oats with fruit! 🥣 Check the Find Recipes tab to match what's already in your fridge."
    },
    {
      keywords: ["expir", "spoil", "waste", "fresh", "rotten", "leftover", "soon"],
      reply:
        "Great way to save food! 🌱 Use soft tomatoes for roasted Tomato Soup, toss wilting spinach into an omelette or dal, and visit the Expiry Tracker tab to prioritize items expiring within 2 days."
    },
    {
      keywords: ["budget", "cheap", "affordable", "save", "money", "student", "under"],
      reply:
        "Cooking on a budget? 💰 Great low-cost meals include Kanda Poha, Crispy Veg Cutlets, Tomato Soup with toast, and Vegetable Pulao—all delicious and wallet-friendly under ₹100!"
    },
    {
      keywords: ["recipe", "cook", "make", "dinner", "lunch", "meal", "hungry", "idea", "today"],
      reply:
        "Here are 3 tasty ideas you can make quickly: 🍲 1) Homestyle Veg Pulao, 2) Spiced Masala Omelette, or 3) Roasted Tomato Soup. You can also hit 'Surprise Me' in the header for a random pick!"
    },
    {
      keywords: ["fridge", "ingredient", "add", "how", "help", "use", "feature"],
      reply:
        "I can help you brainstorm recipes, rescue expiring ingredients, and plan budget-friendly meals! 🧊 Try adding your groceries in 'My Fridge' and then open 'Find Recipes' to see your best matches."
    },
    {
      keywords: ["thank", "thanks", "awesome", "great", "cool", "nice"],
      reply:
        "You're very welcome! 😊 Happy cooking with FridgeChef—let me know anytime you need another meal idea."
    }
  ];

  const FALLBACK_RESPONSES = [
    "That sounds delicious! 🌿 With everyday staples like onions, tomatoes, spices, and whatever veggies you have on hand, a quick stir-fry, pulao, or comforting soup comes together in under 25 minutes.",
    "Great question! 🍽️ If you're deciding what to cook, start with ingredients expiring soonest—pair greens with eggs or paneer, or turn leftover veggies into crispy cutlets or a warm rice bowl.",
    "I'd love to help with that! 🥗 Try asking me about specific ingredients (like eggs, spinach, paneer, or tomatoes), quick budget meals, or ways to reduce food waste."
  ];

  const BOT_AVATAR_SVG = `
    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M6 13.5V16a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2v-2.5" />
      <path d="M6 13.5a3.5 3.5 0 0 1-.4-6.97A4.5 4.5 0 0 1 14.3 5a3.8 3.8 0 0 1 4.1 1.75A3.5 3.5 0 0 1 18 13.5Z" />
    </svg>
  `;

  function getFormattedTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function pickSampleResponse(userText, fallbackCounter) {
    const normalized = userText.toLowerCase().trim();
    for (const entry of SAMPLE_RESPONSES) {
      if (entry.keywords.some((kw) => normalized.includes(kw))) {
        return { reply: entry.reply, usedFallback: false };
      }
    }
    const reply = FALLBACK_RESPONSES[fallbackCounter % FALLBACK_RESPONSES.length];
    return { reply, usedFallback: true };
  }

  function initChatbot() {
    const launcher = document.getElementById("fc-chat-launcher");
    const launcherDot = document.getElementById("fc-launcher-dot");
    const chatWindow = document.getElementById("fc-chat-window");
    const closeBtn = document.getElementById("fc-chat-close");
    const resetBtn = document.getElementById("fc-chat-reset");
    const messagesEl = document.getElementById("fc-chat-messages");
    const form = document.getElementById("fc-chat-form");
    const input = document.getElementById("fc-chat-input");
    const sendBtn = document.getElementById("fc-chat-send");

    if (!launcher || !chatWindow || !messagesEl || !form || !input || !sendBtn) {
      return;
    }

    let isOpen = false;
    let isTyping = false;
    let typingTimer = null;
    let replyTimer = null;
    let fallbackIndex = 0;
    let quickChipsEl = null;

    function scrollToBottom() {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function updateSendButtonState() {
      sendBtn.disabled = isTyping || input.value.trim().length === 0;
    }

    function createMessageRow(sender, text) {
      const row = document.createElement("div");
      row.className = `fc-msg-row ${sender === "user" ? "is-user" : "is-bot"}`;

      if (sender === "bot") {
        const avatar = document.createElement("div");
        avatar.className = "fc-msg-avatar";
        avatar.innerHTML = BOT_AVATAR_SVG;
        row.appendChild(avatar);
      }

      const content = document.createElement("div");
      content.className = "fc-msg-content";

      const bubble = document.createElement("div");
      bubble.className = "fc-msg-bubble";

      const paragraph = document.createElement("p");
      paragraph.textContent = text;
      bubble.appendChild(paragraph);

      const time = document.createElement("span");
      time.className = "fc-msg-time";
      time.textContent = getFormattedTime();

      content.appendChild(bubble);
      content.appendChild(time);
      row.appendChild(content);

      return row;
    }

    function createTypingRow() {
      const row = document.createElement("div");
      row.className = "fc-msg-row is-bot";
      row.id = "fc-typing-indicator";

      const avatar = document.createElement("div");
      avatar.className = "fc-msg-avatar";
      avatar.innerHTML = BOT_AVATAR_SVG;

      const content = document.createElement("div");
      content.className = "fc-msg-content";

      const bubble = document.createElement("div");
      bubble.className = "fc-typing-bubble";
      bubble.setAttribute("aria-label", "FridgeChef AI Assistant is typing");

      for (let i = 0; i < 3; i += 1) {
        const dot = document.createElement("span");
        dot.className = "fc-typing-dot";
        bubble.appendChild(dot);
      }

      content.appendChild(bubble);
      row.appendChild(avatar);
      row.appendChild(content);

      return row;
    }

    function removeTypingIndicator() {
      const existing = document.getElementById("fc-typing-indicator");
      if (existing) {
        existing.remove();
      }
    }

    function renderInitialConversation() {
      clearTimeout(typingTimer);
      clearTimeout(replyTimer);
      isTyping = false;
      messagesEl.innerHTML = "";

      const divider = document.createElement("div");
      divider.className = "fc-date-divider";
      divider.textContent = "Today";
      messagesEl.appendChild(divider);

      messagesEl.appendChild(createMessageRow("bot", WELCOME_MESSAGE));

      quickChipsEl = document.createElement("div");
      quickChipsEl.className = "fc-quick-chips";
      QUICK_PROMPTS.forEach((promptText) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "fc-quick-chip";
        chip.textContent = promptText;
        chip.addEventListener("click", () => {
          sendMessage(promptText);
        });
        quickChipsEl.appendChild(chip);
      });
      messagesEl.appendChild(quickChipsEl);

      updateSendButtonState();
      scrollToBottom();
    }

    function setOpenState(open) {
      isOpen = open;
      chatWindow.hidden = !open;
      launcher.classList.toggle("is-open", open);
      launcher.setAttribute("aria-expanded", String(open));
      launcher.setAttribute(
        "aria-label",
        open ? "Close FridgeChef AI Assistant" : "Open FridgeChef AI Assistant"
      );

      if (open) {
        if (launcherDot) {
          launcherDot.hidden = true;
        }
        scrollToBottom();
        setTimeout(() => {
          input.focus();
        }, 60);
      }
    }

    function sendMessage(rawText) {
      const text = rawText.trim();
      if (!text || isTyping) {
        return;
      }

      if (quickChipsEl) {
        quickChipsEl.hidden = true;
      }

      messagesEl.appendChild(createMessageRow("user", text));
      input.value = "";
      isTyping = true;
      updateSendButtonState();
      scrollToBottom();

      typingTimer = setTimeout(() => {
        removeTypingIndicator();
        messagesEl.appendChild(createTypingRow());
        scrollToBottom();
      }, 160);

      replyTimer = setTimeout(() => {
        removeTypingIndicator();
        const { reply, usedFallback } = pickSampleResponse(text, fallbackIndex);
        if (usedFallback) {
          fallbackIndex += 1;
        }
        messagesEl.appendChild(createMessageRow("bot", reply));
        isTyping = false;
        updateSendButtonState();
        scrollToBottom();
      }, 950);
    }

    launcher.addEventListener("click", () => {
      setOpenState(!isOpen);
    });

    closeBtn?.addEventListener("click", () => {
      setOpenState(false);
    });

    resetBtn?.addEventListener("click", () => {
      renderInitialConversation();
      input.focus();
    });

    input.addEventListener("input", updateSendButtonState);

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage(input.value);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && isOpen) {
        setOpenState(false);
        launcher.focus();
      }
    });

    renderInitialConversation();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initChatbot);
  } else {
    initChatbot();
  }
})();
