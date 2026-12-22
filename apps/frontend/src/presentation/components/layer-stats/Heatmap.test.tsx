import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { Heatmap } from './Heatmap'

const props = {
  ariaLabel: 'テストのヒートマップ',
  rowLabels: ['a', 'b', 'c', 'd'],
  epochs: [1, 2, 3],
  rows: [
    [0, 0.5, 1],
    [0, 0.5, 1],
    [0, 0.5, 1],
    [0, 0.5, null],
  ],
  position: (value: number | null) => value,
  formatValue: (value: number | null) => String(value),
  legend: { low: '0', high: '1' },
}

function cells() {
  return screen.getByRole('img', { name: 'テストのヒートマップ' }).querySelectorAll('rect')
}

describe('Heatmap', () => {
  it('plotHeight を指定すると、その高さを行の数で割る', () => {
    render(<Heatmap {...props} plotHeight={100} />)
    // 1 行 25px、マスは 1px の隙間を空けて 24px
    expect(cells()[0]?.getAttribute('height')).toBe('24')
    expect(screen.getByRole('img', { name: 'テストのヒートマップ' })).toHaveAttribute(
      'height',
      String(20 + 100),
    )
  })

  it('行の名前の欄の幅を変えられる', () => {
    render(<Heatmap {...props} labelWidth={40} />)
    expect(cells()[0]?.getAttribute('x')).toBe('40')
  })
})

describe('Heatmap の凡例', () => {
  it('マスの並ぶ部分の下の中央に置く', () => {
    render(<Heatmap {...props} labelWidth={40} />)
    const legend = screen.getByText('値なし').closest('figcaption')
    expect(legend).toHaveStyle({ justifyContent: 'center', marginLeft: '40px' })
  })
})
