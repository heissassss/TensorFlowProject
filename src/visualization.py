"""
Генерация HTML-карточки с результатами классификации.
gr.HTML — единственный компонент Gradio без проблем совместимости версий.
"""
from src.config import EMOJI


def result_to_html(top5: list[tuple[str, float]]) -> str:
    """
    top5: список [(class_name, probability), ...] длиной 5, по убыванию.
    Возвращает HTML-строку для gr.HTML.
    """
    top_name, top_prob = top5[0]
    top_pct = top_prob * 100

    # ── Строки таблицы ────────────────────────────────────────────────────────
    rows_html = ""
    for rank, (name, prob) in enumerate(top5):
        pct   = prob * 100
        bar_w = max(int(pct * 1.9), 2)
        color = "#4a7cf7" if rank == 0 else "#b0c4e8"
        bold  = "font-weight:600;" if rank == 0 else "color:#444;"

        rows_html += f"""
        <tr style="border-bottom:1px solid #f0f2f8;">
          <td style="padding:8px 6px;white-space:nowrap;{bold}">
            {EMOJI.get(name, '')} {name}
          </td>
          <td style="padding:8px 12px;text-align:right;
                     white-space:nowrap;{bold}">
            {pct:.1f}%
          </td>
          <td style="padding:8px 6px;width:100%;">
            <div style="
              background:{color};height:14px;border-radius:6px;
              width:{bar_w}%;min-width:3px;">
            </div>
          </td>
        </tr>"""

    return f"""
    <div style="font-family:system-ui,-apple-system,sans-serif;padding:6px;">

      <!-- Главный результат -->
      <div style="
        background:linear-gradient(135deg,#eef3ff,#dde8ff);
        border-radius:12px;padding:14px 18px;margin-bottom:14px;
        display:flex;align-items:center;gap:12px;">
        <span style="font-size:2rem;line-height:1;">{EMOJI.get(top_name,'')}</span>
        <div>
          <div style="font-size:1.25rem;font-weight:700;">{top_name}</div>
          <div style="color:#555;font-size:.9rem;">
            Уверенность: <strong>{top_pct:.1f}%</strong>
          </div>
        </div>
      </div>

      <!-- Топ-5 таблица -->
      <div style="font-size:.9rem;color:#888;margin-bottom:4px;">
        Топ-5 предсказаний
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:.9rem;">
        <tbody>{rows_html}</tbody>
      </table>

    </div>"""


def error_html(message: str, tb: str = "") -> str:
    details = f"<pre style='font-size:.75rem;overflow:auto;'>{tb}</pre>" if tb else ""
    return f"""
    <div style="
      font-family:system-ui,sans-serif;padding:12px 16px;
      background:#fff5f5;border:1px solid #fca5a5;border-radius:10px;
      color:#b91c1c;">
      <strong>❌ Ошибка</strong><br><br>
      {message}
      {details}
    </div>"""


def placeholder_html() -> str:
    return """
    <div style="
      font-family:system-ui,sans-serif;
      color:#aaa;text-align:center;padding:40px 20px;
      border:2px dashed #dde;border-radius:12px;">
      <div style="font-size:2.5rem;">🖼️</div>
      <div style="margin-top:8px;">Загрузи изображение и нажми кнопку</div>
    </div>"""
