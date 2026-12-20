const paths = {
  overview:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  pulse:'M2 12h5l3-9 4 18 3-9h5',
  incidents:'M8 5H5v16h14V5h-3 M9 3h6v4H9z M9 12h6 M9 16h4',
  sensor:'M8 8a6 6 0 0 0 0 8 M16 8a6 6 0 0 1 0 8 M5 5a10 10 0 0 0 0 14 M19 5a10 10 0 0 1 0 14 M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  cube:'M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10 M7.5 4.5l9 5',
  report:'M5 2h9l5 5v15H5z M14 2v6h5 M9 17v-3 M12 17v-6 M15 17v-1',
  settings:'M10 2h4l.7 2.6 2.3 1.3 2.6-.6 2 3.5-2 2v2.4l2 2-2 3.5-2.6-.6-2.3 1.3L14 22h-4l-.7-2.6L7 18.1l-2.6.6-2-3.5 2-2v-2.4l-2-2 2-3.5 2.6.6 2.3-1.3z M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
  shield:'M12 2 4 5v6q0 7 8 11 8-4 8-11V5z M8.5 12l2.4 2.4 4.8-5',
  gauge:'M3 18a10 10 0 1 1 18 0H3z M12 14l4-6 M5 13h1 M18 13h1 M12 6v1',
  review:'M15 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M3 21v-2q0-5 8-5l2 .2 M15 18l2 2 5-6',
  spark:'M10 4Q11 12 18 13 11 14 10 22 9 14 2 13 9 12 10 4Z M18 2v7 M14.5 5.5h7 M20 17v4 M18 19h4',
  play:'M6 4v16l14-8z', send:'M21 3 3 10l8 3 3 8z M11 13 21 3',
  arrow:'M4 12h16 M14 6l6 6-6 6', plus:'M5 12h14 M12 5v14',
  sliders:'M3 6h5m4 0h9M3 12h11m4 0h3M3 18h3m4 0h11 M8 4h4v4H8z M14 10h4v4h-4z M6 16h4v4H6z',
  refresh:'M20 11a8 8 0 1 0-2 7 M20 4v7h-7', menu:'M3 6h18 M3 12h18 M3 18h18',
  check:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M8 12l3 3 5-6',
  alert:'M12 3 2 21h20z M12 10v4 M12 17v.2',
  clock:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 7v5l3 2',
}
export type SymbolName = keyof typeof paths
export function Icon({ name, size = 20 }: { name: SymbolName; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24"
    fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>
}
