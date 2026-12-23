import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useEffect, useState } from 'react'
import { beforeEach, describe, expect, it } from 'vitest'

import type { LossKind } from '../../../entity/training/loss'
import type { LossClassSettings } from '../../../entity/training/loss-classes'
import { defaultLossClassSettings } from '../../../entity/training/loss-classes'
import type { DatasetClassesState } from '../dataset/use-dataset-classes'

import { LossClassField } from './LossClassField'

/**
 * 損失のクラスごとの値の入力。選んだ損失に合わせた表が出て、入力が設定に入ることを確かめる。
 */

const READY: DatasetClassesState = {
  status: 'ready',
  classes: ['background', 'bloccolli', 'catted_bloccolli'],
}

/** 最後に入った値(Harness が値の変化ごとに入れる) */
const seen: LossClassSettings[] = []
const latestValue = (): LossClassSettings => seen.at(-1) ?? defaultLossClassSettings()

beforeEach(() => {
  seen.length = 0
})

function Harness({
  kind,
  classes = READY,
  initial = defaultLossClassSettings(),
}: {
  readonly kind: LossKind
  readonly classes?: DatasetClassesState
  readonly initial?: LossClassSettings
}) {
  const [value, setValue] = useState(initial)
  useEffect(() => {
    seen.push(value)
  }, [value])
  return (
    <LossClassField
      kind={kind}
      value={value}
      onChange={(update) => setValue((current) => update(current))}
      classes={classes}
      messages={[]}
    />
  )
}

describe('LossClassField', () => {
  it('CrossEntropy: 「使う」にすると、クラスごとに重み 1 の行が出て、値を変えられる', async () => {
    const user = userEvent.setup()
    render(<Harness kind="cross_entropy" />)

    await user.click(screen.getByLabelText('クラスごとの重みを使う'))
    expect(latestValue().classWeights).toEqual([1, 1, 1])
    expect(screen.getByText('catted_bloccolli')).toBeInTheDocument()

    const background = screen.getByLabelText('background の値')
    await user.clear(background)
    await user.type(background, '0.05')
    expect(latestValue().classWeights).toEqual([0.05, 1, 1])
    // 入力途中の「0.」で文字が消えない
    expect(background).toHaveValue(0.05)

    await user.click(screen.getByLabelText('クラスごとの重みを使う'))
    expect(latestValue().classWeights).toBeNull()
  })

  it('クラス名が分からなければ「使う」にできない(データセットを選ぶ案内を出す)', () => {
    render(<Harness kind="cross_entropy" classes={{ status: 'unavailable' }} />)
    expect(screen.getByLabelText('クラスごとの重みを使う')).toBeDisabled()
    expect(screen.getByText('データセットを選ぶと、クラス名が出ます。')).toBeInTheDocument()
  })

  it('値の数がクラス数と違えば、合わせるボタンで作り直せる(ある値は残す)', async () => {
    const user = userEvent.setup()
    render(
      <Harness
        kind="cross_entropy"
        initial={{ classWeights: [0.1, 2], excludedClasses: [], classAlpha: null }}
      />,
    )
    await user.click(screen.getByRole('button', { name: 'クラス数(3)に合わせる' }))
    expect(latestValue().classWeights).toEqual([0.1, 2, 1])
  })

  it('Dice: チェックしたクラスを平均から外す', async () => {
    const user = userEvent.setup()
    render(<Harness kind="dice" />)
    await user.click(screen.getByLabelText('background を平均から外す'))
    expect(latestValue().excludedClasses).toEqual([0])
    await user.click(screen.getByLabelText('background を平均から外す'))
    expect(latestValue().excludedClasses).toEqual([])
  })

  it('Focal: 「使う」にすると α 0.25 の行が出る', async () => {
    const user = userEvent.setup()
    render(<Harness kind="focal" />)
    await user.click(screen.getByLabelText('クラスごとの α を使う'))
    expect(latestValue().classAlpha).toEqual([0.25, 0.25, 0.25])
  })

  it('クラスごとの値のない損失(Boundary)では何も出さない', () => {
    const { container } = render(<Harness kind="boundary" />)
    expect(container).toBeEmptyDOMElement()
  })
})
