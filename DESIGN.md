---
name: Credit Risk Sandbox
description: "Premium Fintech для исследовательской лаборатории кредитного риска"
colors:
  paper: "#F4F2EC"
  surface: "#FFFDF9"
  teal: "#102F35"
  muted: "#63706B"
  olive: "#91813C"
  olive-ink: "#675820"
  rule: "#DDDCD3"
  control-border: "#7A847E"
  risk-down: "#287E83"
  risk-up: "#AD5945"
typography:
  display:
    fontFamily: "Inter Tight, Inter, system-ui, sans-serif"
    fontSize: "clamp(36px, 6vw, 72px)"
    fontWeight: 400
    lineHeight: 1.04
    letterSpacing: "-0.04em"
  headline:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "28px"
    fontWeight: 600
    lineHeight: 1.2
  body:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  flat: "0px"
  control: "4px"
  panel: "8px"
  landing-cta: "999px"
spacing:
  half: "4px"
  unit: "8px"
  compact: "12px"
  field: "16px"
  panel: "24px"
  group: "32px"
  section: "64px"
components:
  panel:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.teal}"
    rounded: "{rounded.panel}"
    padding: "{spacing.panel}"
  input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.teal}"
    rounded: "{rounded.control}"
    padding: "10px"
  button-primary:
    backgroundColor: "{colors.teal}"
    textColor: "#ffffff"
    rounded: "{rounded.control}"
    padding: "12px"
---

# Дизайн-система Credit Risk Sandbox

<!-- impeccable:design-map -->
Name: Credit Risk Sandbox
Colors: paper #F4F2EC, surface #FFFDF9, teal #102F35, muted #63706B, olive #91813C, olive-ink #675820, rule #DDDCD3, control-border #7A847E, risk-down #287E83, risk-up #AD5945
Fonts: Inter Tight (display); Inter (headline, body)
Spacing: half 4px, unit 8px, compact 12px, field 16px, panel 24px, group 32px, section 64px
Radius: flat 0px, control 4px, panel 8px, landing-cta 999px
Map: docs/design/Credit_Risk_Sandbox_Design_v2_Treasury.pdf
Map: docs/design/treasury-management-fintech-landing-page-v1.zip
Map: PRODUCT.md
Full: .impeccable/design-full.md (read a section when you need its detail)

## Components

- **Панели Playground.** Профиль, настройки запуска и пустой Overview используют поверхность с тонкой границей и скруглением панели. Внутренний отступ уменьшается до 16 px на мобильных экранах.
- **Поля и списки выбора.** Светлая поверхность, контрастная граница и скругление элемента управления. У поля есть видимая подпись и бирюзовый контур клавиатурного фокуса.
- **Основная кнопка.** Тёмно-бирюзовый фон, белый текст и скругление элемента управления. Недоступное действие показано с уменьшенной непрозрачностью.
- **Вкладки результата.** Активное представление отмечено тёмной нижней линией и состоянием кнопки. Подпись остаётся видимой.
- **Диалоги профиля и версий.** На узких экранах открываются поверх затемнённого фона, поддерживают клавиатурное закрытие и возвращают фокус к открывшей кнопке.
- **Registry.** Семейства и версии представлены строками с разделителями. Выбранная строка выделяется фоном, а свойства версии показаны в отдельной панели.
