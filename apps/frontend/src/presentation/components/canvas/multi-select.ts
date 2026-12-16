/**
 * Shift+クリックでノードを複数選択できるようにするための印(クラス名)。
 *
 * React Flow は、範囲選択のキー(Shift)を押しながらの押下を、ノードの上でも範囲選択の始まりとして
 * 横取りする。'nokey' の付いた要素の上ではそれをしないので、ノードの中身にこのクラスを付けて、
 * Shift+クリックがノードに届くようにする(空いている所での Shift+ドラッグは範囲選択のまま)。
 *
 * React Flow のノードの外枠(.react-flow__node)には付けない。'nokey' の中にフォーカスがあると、
 * Delete キーなどのキー操作も無視されるためである(外枠はフォーカスを受けるが、中身は受けない)。
 */
export const MULTI_SELECT_TARGET_CLASS = 'nokey'

/** 複数選択に使うキー。Shift に加え、React Flow の既定(Ctrl / Mac の Cmd)も残す */
export const MULTI_SELECTION_KEYS = ['Shift', 'Control', 'Meta']
