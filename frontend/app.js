const chatButton = document.getElementById("chat-button");
const chatWindow = document.getElementById("chat-window");
const sendBtn = document.getElementById("send-btn");
const input = document.getElementById("chat-input");
const messages = document.getElementById("chat-messages");

// 버튼 누르면 챗봇 창 열기/닫기
chatButton.onclick = () => {
  if (chatWindow.style.display === "flex") {
    chatWindow.style.display = "none";
  } else {
    chatWindow.style.display = "flex";
  }
};

// 메시지 UI 추가 함수
function addMessage(content, sender) {
  const div = document.createElement("div");
  div.className = sender === "user" ? "msg user" : "msg bot";
  div.innerText = content;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

// 메시지 보내기
async function sendMessage() {
  const text = input.value.trim();
  if (!text) return;

  addMessage(text, "user");
  input.value = "";

  try {
    const response = await fetch("http://localhost:8085/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text })
    });

    const data = await response.json();
    addMessage(data.answer, "bot");

  } catch (error) {
    addMessage("서버 연결 오류.", "bot");
  }
}

sendBtn.onclick = sendMessage;
input.addEventListener("keypress", (e) => {
  if (e.key === "Enter") sendMessage();
});
