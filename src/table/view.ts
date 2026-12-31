import type { Card as GameCard, ComboKind, RoundResult, Seat, Standing } from '../game';

export type Suit = GameCard['suit'];

export type TablePhase =
  | 'lobby'
  | 'deal'
  | 'confirm'
  | 'give'
  | 'distribute'
  | 'receive'
  | 'playing'
  | 'returning'
  | 'picking'
  | 'roundOver'
  | 'matchOver';

export type Position = 'bottom' | 'right' | 'top' | 'left';

export type IdentityTone = 'own' | 'enemy' | 'solo-revealed' | 'solo-hidden' | 'unknown';

/** 牌所在区域；布局引擎据此算出坐标。 */
export type CardZone = 'hand' | 'seat' | 'center' | 'pool' | 'tribute' | 'deck';

export type EnterFrom = 'deck' | 'seat' | 'hand' | 'center';

export interface TableCard {
  readonly id: string;
  readonly rank: string;
  readonly suit: Suit;
  readonly zone: CardZone;
  /** 手牌与牌背区的归属座位。 */
  readonly seat: Seat | null;
  /** 同区域内的顺序（从 0 开始）。 */
  readonly index: number;
  readonly faceUp: boolean;
  readonly selected: boolean;
  readonly forbidden: boolean;
  /** 尚未出现（发牌中 / 未摊开）。 */
  readonly hidden: boolean;
  /** 首次出现时的来源，用于入场动画。 */
  readonly enterFrom: EnterFrom | null;
}

export interface TableSeat {
  readonly seat: Seat;
  readonly position: Position;
  readonly name: string;
  readonly score: number;
  readonly remaining: number;
  readonly identity: string | null;
  readonly identityTone: IdentityTone;
  readonly isYou: boolean;
  readonly isAI: boolean;
  readonly active: boolean;
  readonly confirmed: boolean;
  readonly revealed: boolean;
  readonly finished: boolean;
  /** 收到的贡牌。 */
  readonly received: readonly TableCard[];
  /** 局末亮出的手牌。 */
  readonly openHand: readonly TableCard[];
}

export interface LastPlay {
  readonly seat: Seat;
  readonly label: string;
  readonly cardIds: readonly string[];
}

export interface TableView {
  readonly phase: TablePhase;
  readonly phaseLabel: string;
  readonly seats: readonly TableSeat[];
  readonly cards: readonly TableCard[];
  readonly deckRemaining: number;
  readonly lastPlay: LastPlay | null;
  /** 中央区域说明文案。 */
  readonly caption: string | null;
  /** 回牌池标题（如“回牌”/“选回牌”）。 */
  readonly poolTitle: string | null;
  readonly canPick: boolean;
  readonly pickHold: boolean;
  readonly deadline: number | null;
  readonly banner: string | null;
  readonly passSeat: Seat | null;
  readonly result: RoundResult | null;
  readonly standings: readonly Standing[] | null;
  readonly scores: readonly number[];
  readonly target: number;
  readonly roundNumber: number;
}

export const SUIT_SYMBOL: Record<Suit, '♠' | '♥' | '♦' | '♣'> = {
  S: '♠',
  H: '♥',
  D: '♦',
  C: '♣',
};

export const PHASE_LABEL: Record<TablePhase, string> = {
  lobby: '准备开始',
  deal: '发牌',
  confirm: '确认手牌',
  give: '贡牌',
  distribute: '分配贡牌',
  receive: '确认收牌',
  playing: '出牌',
  returning: '回牌',
  picking: '选回牌',
  roundOver: '本局结束',
  matchOver: '长局结束',
};

export const KIND_LABEL: Record<ComboKind, string> = {
  single: '单牌',
  pair: '一对',
  triple: '三张',
  straight: '顺子',
  flush: '同花',
  'full-house': '一铺',
  bomb: '炸弹',
  'straight-flush': '同花顺',
};

export const DEFAULT_NAMES = ['你', '电脑 A', '电脑 B', '电脑 C'] as const;

/** 视角固定：座位 0 永远在下方。 */
export function seatPosition(viewerSeat: Seat, seat: Seat): Position {
  const relative = (seat - viewerSeat + 4) % 4;
  return relative === 0
    ? 'bottom'
    : relative === 1
      ? 'right'
      : relative === 2
        ? 'top'
        : 'left';
}

export function cardsInZone(view: TableView, zone: CardZone): readonly TableCard[] {
  return view.cards.filter((card) => card.zone === zone);
}

export function seatById(view: TableView, seat: Seat): TableSeat | undefined {
  return view.seats.find((item) => item.seat === seat);
}

export function cardById(view: TableView, id: string): TableCard | undefined {
  return view.cards.find((card) => card.id === id);
}
