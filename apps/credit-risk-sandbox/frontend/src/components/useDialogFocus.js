import { useEffect, useRef } from 'react';

const focusableSelector = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export default function useDialogFocus(onClose, returnFocusRef, fallbackFocus) {
  const dialogRef = useRef(null);
  const closeRef = useRef(onClose);

  useEffect(() => { closeRef.current = onClose; }, [onClose]);
  useEffect(() => {
    const dialog = dialogRef.current;
    const previousFocus = returnFocusRef?.current || document.activeElement;
    const focusable = () => [...dialog.querySelectorAll(focusableSelector)]
      .filter((element) => element.getClientRects().length > 0);
    (focusable()[0] || dialog).focus();

    const onKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        closeRef.current();
      } else if (event.key === 'Tab') {
        const elements = focusable();
        if (!elements.length) {
          event.preventDefault();
          dialog.focus();
        } else if (event.shiftKey && (document.activeElement === elements[0] || !dialog.contains(document.activeElement))) {
          event.preventDefault();
          elements[elements.length - 1].focus();
        } else if (!event.shiftKey && (document.activeElement === elements[elements.length - 1] || !dialog.contains(document.activeElement))) {
          event.preventDefault();
          elements[0].focus();
        }
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      const target = returnFocusRef ? returnFocusRef.current : previousFocus;
      if (target?.isConnected && target !== document.body && !target.disabled) target.focus();
      else fallbackFocus?.()?.focus();
    };
  }, [returnFocusRef, fallbackFocus]);
  return dialogRef;
}
