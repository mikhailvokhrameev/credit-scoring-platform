const TYPE_COLORS = {
  lgbm:     'bg-blue-100 text-blue-700',
  xgb:      'bg-orange-100 text-orange-700',
  catboost: 'bg-green-100 text-green-700',
  logreg:   'bg-purple-100 text-purple-700',
};

export default function ModelTypeBadge({ type }) {
  const color = TYPE_COLORS[type?.toLowerCase()] ?? 'bg-gray-100 text-gray-700';
  return (
    <span className={`inline-block flex-none max-w-[40%] break-words px-2 py-0.5 rounded-full text-[10px] font-bold uppercase ${color}`}>
      {type}
    </span>
  );
}
