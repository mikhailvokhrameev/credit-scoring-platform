import useDialogFocus from "./useDialogFocus";

export default function ConfirmModal({ message, onConfirm, onCancel, fallbackFocus, error, pending }) {
  const dialogRef = useDialogFocus(onCancel, undefined, fallbackFocus);
  return (
    <div className="fixed inset-0 bg-black/50 z-[10000] flex items-center justify-center p-4" role="dialog" aria-modal="true" aria-labelledby="confirm-dialog-title" aria-describedby="confirm-dialog-description" tabIndex={-1} ref={dialogRef}>
      <div className="bg-card border border-border rounded-md p-6 shadow-xl w-full max-w-[340px] text-center">
        <h2 id="confirm-dialog-title" className="text-lg font-semibold text-main mb-2">Are you sure?</h2>
        <p id="confirm-dialog-description" className="text-sm text-muted mb-6">{message}</p>
        {error && <p role="alert" className="text-sm text-error mb-4">{error}</p>}
        <div className="flex gap-3">
          <button
            className="flex-1 py-2 text-sm font-medium border border-border text-main hover:bg-hover-bg rounded-sm transition-all"
            disabled={pending}
            onClick={onCancel}
          >
            Cancel
          </button>
          <button
            className="flex-1 py-2 text-sm font-medium bg-error text-white dark:text-[#102F35] hover:opacity-90 rounded-sm transition-all"
            disabled={pending}
            onClick={onConfirm}
          >
            {pending ? "Deleting..." : "Delete"}
          </button>
        </div>
      </div>
    </div>
  );
}
